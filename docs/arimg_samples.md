# Module 14 results: VQ tokenizer and Janus-style unified AR model, reference runs

Produced by `python -m nano_everything.arimg_train eval-tokenizer ...` and
`python -m nano_everything.arimg_train eval --ckpt ... --tag ...` (see `docs/arimg_tutorial.md`
§7–§8). The released checkpoints are `$NANO_DATA/arimg/ckpt/tokenizer.pt` (run `tok1024`),
`unified.pt` (run `unified`) and `gen_only.pt` (run `gen_only`). Full JSON:
`arimg_samples/tokenizers.json`, `arimg_samples/metrics_unified.json`,
`arimg_samples/metrics_gen_only.json`.

## Tokenizers (`train-tokenizer`, 30k steps each, batch 128, three runs sharing one H200 for 63 min)

Conv encoder–decoder with `f = 4` (64x64 → 16x16 codes), 8-dimensional l2-normalised codes,
EMA codebook (γ 0.99) with dead-code reset, `L1 + L2 + 0.25·commit`. 5 000 val images:

| Run | codes | PSNR | SSIM | usage | perplexity |
|---|---|---|---|---|---|
| `tok256` | 256 x 8 | 25.04 | 0.819 | 1.000 | 246 |
| `tok1024` (released as `tokenizer.pt`) | 1024 x 8 | 26.04 | 0.853 | 1.000 | 968 |
| `tok4096` | 4096 x 8 | 26.80 | 0.875 | 1.000 | 3785 |

Every codebook is fully used with a perplexity at 94–96% of its size. Each 4x doubling of
the codebook buys about 0.8–1.0 dB. Eight val round trips of the released tokenizer:

![VQ round trips, tok1024 at 30k steps](arimg_samples/tokenizer_recon_1024.png)

Layout and colour survive; texture (fur, fabric, foliage) is smoothed, as expected for a
tokenizer trained without LPIPS or a discriminator.

## Unified model (`train`, run `unified`, 30k steps, 71 min on a shared H200)

Base TinyStories LM (4 layers, d 512) + 6 specials, code embedding + generation head, frozen
Module 2 ViT + fresh PatchMerger adaptor; 26.9M trainable parameters; 128 generation + 64
understanding sequences per step; caption dropout 0.1. Val generation NLL on a fixed batch of
512 images (bits per image token): 8.31 (4k), 8.00 (6k), 7.82 (8k), 7.74 (10k), 7.69 (12k),
7.65 (14k), 7.60 (18k), 7.57 (22k), 7.55 (26k), 7.54 (30k).

Progress sheets (the same eight prompts, 2 samples each, cfg 3) are in the run directory
as `samples_002000.png` … `samples_030000.png`; the final one:

![samples at 30k](arimg_samples/samples_030000.png)

## Generation-only model (`train --no-understanding`, run `gen_only`, 20k steps)

Same recipe without the ViT, adaptor and understanding loss (23.8M trainable), 20k steps, 32
min on the shared H200. Val generation NLL: 7.52 (8k), 7.48 (10k), 7.44 (12k), 7.41 (14k),
7.38 (20k) bits per image token, i.e. 0.25 bits *below* the unified run at matched steps
(unified: 7.82 at 8k, 7.69 at 12k, 7.65 at 14k). Its 20k sample sheet (same eight prompts):

![gen_only samples at 20k](arimg_samples/samples_gen_only_020000.png)

The gen-only eval sheets are `arimg_samples/eval_samples_gen_only.png` and
`arimg_samples/eval_templates_gen_only.png`.

## Metrics (`eval`, 2 000 val images for NLL, 300 val captions for the judge, 1 000 images for understanding)

| | `unified` 30k | `gen_only` 20k | baselines |
|---|---|---|---|
| bits / image token, conditional | **7.54** | **7.38** | uniform 10.00; unigram 9.91; random init 10.45 |
| bits / image token, unconditional | 7.56 | 7.41 | |
| judge main-noun recovery, cfg 1 / 2 / 4 | 0.080 / 0.187 / **0.203** | 0.143 / 0.233 / **0.353** | real photo 0.377; VQ round trip of real 0.253; shuffled prompt 0.047; unconditional 0.043; random init 0.040 |
| judge content-word precision, cfg 1 / 2 / 4 | 0.044 / 0.103 / **0.119** | 0.076 / 0.116 / **0.195** | real 0.194; shuffled 0.020 |
| sharpness (mean abs Laplacian), cfg 4 | 0.077 | 0.084 | real 0.132; VQ round trip 0.080 |
| colour-template pass rate, cfg 1 / 2 / 4 | 0.255 / 0.391 / **0.510** | 0.292 / 0.438 / **0.562** | unconditional 0.146 |
| understanding BLEU-1 / BLEU-4 (64-px inputs) | **0.610** / 0.198 | — | Module 2 VLM on the same 64-px inputs 0.589 / 0.192; on 224-px photos 0.616 / 0.208 |

Twelve val captions with the real photo and samples at cfg 1 / 2 / 4 (judge caption at
cfg 4 under each row):

![eval samples](arimg_samples/eval_samples.png)

The 6 x 8 colour-template grid at cfg 4 (rows: red, yellow, green, blue, white, black;
columns: bus, car, train, truck, umbrella, kite, boat, fire hydrant):

![colour templates](arimg_samples/eval_templates.png)

Twelve understanding-path captions (reference in brackets) from `metrics_unified.json`:

- A living room with a couch, chair, and a fireplace. [A woman stands in the dining area at the table.]
- A herd of sheep standing on top of a lush green field. [A big burly grizzly bear is show with grass in the background.]
- A living room with a couch, chair, and television. [Bedroom scene with a bookcase, blue comforter and window.]
- A stop sign and a no parking sign on a street. [A stop sign is mounted upside-down on it's post.]
- A stuffed bear is sitting on a chair. [Three teddy bears, each a different color, snuggling together.]
- A man riding skis down a snow covered slope. [A woman posing for the camera standing on skis.]
- A kitchen with a refrigerator, microwave, and a stove. [A kitchen with a refrigerator, stove and oven with cabinets.]
- A young man in a baseball uniform throwing a ball. [A couple of baseball player standing on a field.]

## Showcase

`scripts/make_arimg_showcase.py`: 120 held-out captions + 48 colour templates, cfg 3, one
sample each, judged by Module 2's VLM. Main noun recovered for 20/120 val captions (17%;
real photos 42/120 = 35%, shuffled prompts 3/120 = 2%); colour check 22/48 (46%). The eight
kept examples, the worst cases and the selection rule are in
[arimg_samples/showcase.md](arimg_samples/showcase.md).

![showcase](arimg_samples/showcase_gallery.gif)

