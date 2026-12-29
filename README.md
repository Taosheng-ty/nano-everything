<div align="center">

# nano-everything

**Eighteen modern AI systems, each grown from the same small Transformer (400 lines of code). Each one a handout, a test suite, and a model you can actually play with.**

[![tests](https://img.shields.io/badge/tests-526-brightgreen)](#how-grading-works)
[![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![gpu](https://img.shields.io/badge/trains%20on-1%20GPU%2C%20hours-orange)](#what-you-can-train)

<img src="docs/hero.gif" alt="the base model and seventeen of the eighteen modules, each tile a real run of its released checkpoint" width="920">

*Every clip is a real run of a released checkpoint: models trained in this repo, on one GPU, in hours. Amber = what went in, green = what came out.* Posters, the one-minute promo video (English and Chinese) and a QR code are in [docs/share](docs/share).

</div>

---

Most "build X from scratch" repos give you one system. Most courses give you theory and a
quiz. **nano-everything** is the thing in between: you start from a plain decoder-only
Transformer (the one from Stanford's CS336 Assignment 1, kept unchanged in
`nano_everything/core/modules.py`) and, module by module, grow it into eighteen systems:

- **Text**: an LLM serving engine, a diffusion language model, a mixture of experts, six
  attention variants, quantization to int8 / FP8 / int4, speculative decoding.
- **Vision and generation**: a vision-language model, a flow-matching image generator, a video
  generator, CLIP / SigLIP, an autoregressive image model, real video in a 3-D VAE latent.
- **Speech and audio**: ASR and TTS, an omni-modal model that hears and sees, a
  speech-to-speech audio LM on a neural codec you train yourself.
- **Decisions and world models**: a JEPA world model, three kinds of decision model, a
  vision-language-action policy.

Each module is a **handout** in the CS336 style (short theory, a problem box with points, a
"Notice" paragraph that tells a researcher what to look at), a **skeleton** whose docstrings
are the spec, a **reference** solution, and a **test file** that grades one `-k` filter per
section. Where an exact oracle exists we use it: the uncached decode loop for the engine, a
deterministic simulator for the video and world-model tracks, a reference library for losses.

And every module ends with **a model you can play with**: a captioner that describes your
photo, a diffusion LM that fills in the middle of a story, a planner that imagines its way
across a grid world, a TTS voice you can transcribe back. Every output in this README comes from the exact checkpoints you can download,
selected by a script whose pass rate and worst cases are linked next to each gallery.

## Quick start

```bash
git clone https://github.com/Taosheng-ty/nano-everything.git && cd nano-everything
uv sync && source .venv/bin/activate      # or: pip install -e .
bash scripts/download_checkpoints.sh       # ~4 GB of model-only weights → data/<track>/ckpt/
python -m pytest modules -q                # grade every module against the reference solutions
python test_with_impl.py reference modules/00_core/test_kv_cache.py modules/01_engine/test_engine.py
                                           # Module 1 picks its implementation this way; the plain run skips it
                                           # (CPU-only is fine: ~1 min; GPU tests skip themselves)

# play, no training needed
python -m nano_everything.engine.play chat --prompt "Once upon a time"   # paged KV cache + speculative decoding
python -m nano_everything.vlm.train play --image your_photo.jpg        # caption your own image
python -m nano_everything.dlm.play --text "Tom found a ___ in the garden."  # masked diffusion LM infilling
python -m nano_everything.jepa.play --start 7,0 --goal 4,2             # plan in a learned latent world model
python -m nano_everything.speech.train say --text "the quick brown fox"  # TTS → .wav, then ASR it back
```

To *implement* a module instead of just running it: open `modules/NN_<track>/README.md`, edit
`nano_everything/<track>/skeleton.py`, and run the tests against your code:

```bash
DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k "forward_mask or sample_t"
```

**What you need.** Reading, implementing and grading needs only a CPU (the tensor-parallel and expert-parallel tests want two GPUs and skip otherwise). Playing with the
released checkpoints runs on CPU too (seconds per request; the serving-engine kernels and
CUDA-graph sections need a GPU). Training your own models needs one NVIDIA GPU; the times
below are on an H200, a 24 GB consumer card is 2-4x slower. TinyStories (2 GB), MNIST and UCF-101 (7 GB,
Module 17 only) download on first use; COCO 2017 (19 GB raw, ~6 GB once prepared at 64-224 px)
and LJSpeech (2.6 GB) are one manual download each, walked through in their handouts; BlockWorld
is synthetic. Everything prepared is about 17 GB, plus 4 GB of released checkpoints. `NANO_DATA` (default `./data`) is the single root for all of it.

## The modules

| # | Module | You build | You play | Oracle |
|---|---|---|---|---|
| 1 | [LLM serving engine](modules/01_engine/README.md) | paged KV cache, prefix caching, continuous batching, chunked prefill, speculative decoding (n-gram + draft model, rejection sampling), Triton decode + FlashAttention-style prefill kernels, CUDA graphs, FP8 KV, tensor parallel | `engine.play compare`: same text as naive decode, **about 6× faster**, prefix-cache hits on a shared system prompt | bit-exact vs. the uncached loop |
| 2 | [Vision-language model](modules/02_vlm/README.md) | ViT with 2D RoPE, patch merger, M-RoPE, DeepStack, image tokens inside the LM, two-stage training, catastrophic forgetting and the text-mix fix | caption any image; BLEU-1 **0.62** / BLEU-4 0.21 on COCO val | shape/equivalence tests + held-out BLEU |
| 3 | [Diffusion language model](modules/03_dlm/README.md) | masked discrete diffusion (LLaDA/MDLM): forward process, ELBO, bidirectional denoiser, confidence/random remasking samplers, infilling | generate, continue, and **fill in the middle** of TinyStories with a step-count dial | analytic ELBO terms |
| 4 | [Text + image → image](modules/04_imggen/README.md) | flow matching, DiT with adaLN-Zero, in-context image conditioning, classifier-free guidance | colorize, inpaint, and text-to-image at 64×64 on COCO | closed-form flow targets |
| 5 | [Text + image → video](modules/05_video/README.md) | spatio-temporal patches, 3D RoPE, video DiT, first-frame and prefix conditioning | generate 16-frame clips of digits moving as the text says | deterministic Moving-MNIST simulator |
| 6 | [Speech](modules/06_speech/README.md) | mel front end, CTC forward algorithm from scratch, Transformer ASR with SpecAugment, beam search; Tacotron-lite TTS with Griffin-Lim | **WER 5.7%** on LJSpeech; say a sentence, transcribe your own voice | CTC vs. `torch.nn.CTCLoss`, WER |
| 7 | [JEPA world model](modules/07_jepa/README.md) | I-JEPA latent prediction, EMA target encoder, collapse diagnostics, action-conditioned latent dynamics, CEM planning | watch the planner imagine and then execute a path through walls | exact grid dynamics |
| 8 | [Decision models](modules/08_decision/README.md) | behaviour cloning, Decision Transformer with return conditioning, flow-matching policy, planning in the JEPA model, one table for all | pick any start and goal, compare the four policies frame by frame | BFS shortest path |
| 9 | [Mixture of Experts](modules/09_moe/README.md) | top-k routing, grouped dispatch, Switch aux loss, z-loss, DeepSeek's aux-loss-free bias balancing, dense→MoE upcycling, expert parallel all-to-all | generate from the MoE and print which experts each token went to | dense baseline at equal FLOPs |
| 10 | [Omni-modal LM: hear and see](modules/10_omni/README.md) | Whisper-style audio encoder at 25 tokens/s, audio and image tokens in one stream behind boundary tokens, TMRoPE, a two-stage recipe that keeps the text model intact | one checkpoint transcribes speech (WER 8.7%), captions photos, and judges whether a spoken caption matches a picture (80% on real recordings) | text path bit-exact with the base LM; Module 2 and 6 encoders reused exactly |
| 11 | [Speech in, speech out: neural codec + audio LM](modules/11_audio/README.md) | SoundStream/EnCodec causal codec at 50 Hz, residual VQ with EMA codebooks and dead-code reset, Mimi's semantic codebook distilled from the ASR encoder, MusicGen delay pattern, one Transformer over text + 8 code streams | round-trip your own speech at 4 down to 0.5 kbps and hear what each codebook adds; continue a 2-second speech prompt in speech | codec judged by Module 6's recogniser (WER before vs. after) |
| 12 | [CLIP and SigLIP](modules/12_clip/README.md) | dual encoder on a shared unit sphere (Module 2's ViT, the base LM pooled at EOT), learnable temperature, CLIP InfoNCE and SigLIP sigmoid losses, the batch-size experiment, COCO retrieval, zero-shot classification | type a caption and get the top-5 held-out COCO images; name a few classes and get zero-shot probabilities (CIFAR-10 **0.28** vs 0.10 chance) | rank of the caption's own image among 5k held-out; random-init and label-using baselines in every table |
| 13 | [Attention variants](modules/13_attn/README.md) | GQA with MHA→GQA conversion, MLA with decoupled RoPE and the absorbed inference path, sliding window with a rolling cache, Gated DeltaNet (chunked WY form), Qwen3-Next's 3:1 hybrid, cache accounting | `attn.train compare`: six variants continue one prompt; MLA at **1/7 of MHA's cache** for +0.016 nats, Gated DeltaNet **0.023 nats lower loss** with a fixed 0.55 MiB state | GQA bit-exact vs. MHA; absorbed MLA = naive MLA; chunked delta rule = sequential recurrence |
| 14 | [Autoregressive image generation](modules/14_arimg/README.md) | l2-normalised VQ codebook with EMA and dead-code reset, conv tokenizer at f=4, image codes as LM tokens with 2-D rotary positions, CFG on logits, KV-cached raster decode, Janus-Pro decoupling | write a 64×64 image token by token from a caption; caption a photo with the same model; VQ round-trip any image | codebook arithmetic by hand, text path bit-exact with the base LM; every score next to a real-photo ceiling and a shuffled-prompt chance row |
| 15 | [Vision-Language-Action](modules/15_vla/README.md) | OpenVLA-style action tokens with loss on actions only, action chunking, OpenVLA-OFT parallel decoding, a π0-style flow-matching action expert attending into the VLM, π0.5's two-stage recipe | type an instruction on a two-square scene and watch both heads decode chunks and walk, graded against BFS | BFS in the exact simulator; Module 8's state policy, a vision-only twin and random as baselines |
| 16 | [Quantization](modules/16_quant/README.md) | FP8 W8A8 via `torch._scaled_mm`, int4 with GPTQ and AWQ, int8 SmoothQuant, bit-faithful MXFP4 and NVFP4, int8 / fp8 KV cache, QAT with a straight-through estimator, QLoRA on NF4, a Triton W4A16 kernel | `quant.train play`: fp16 and its 2.7× smaller int4 copy side by side, every differing token highlighted; FP8 W8A8 costs **0.005 nats** with no calibration | fixed-batch val loss vs. fp16, greedy agreement, `x @ dequant(W)ᵀ` for the kernel |
| 17 | [Real video in a 3-D causal VAE latent](modules/17_rvideo/README.md) | 3-D causal VAE (causal convs, 4x/4x, first frame alone), latent DiT reusing Module 5, action-classifier judge, Fréchet distance and baselines | give a held-out UCF-101 first frame + "a person surfing" and get 4 s of motion the judge labels correctly 51% of the time (real clips 52%) | judge + Fréchet distance vs real, repeat-first-frame and same-class baselines |
| 18 | [Speculative decoding](modules/18_specdec/README.md) | the Leviathan/Chen rejection rule with cache rollback, a draft LM, Medusa heads, EAGLE's feature drafter, DFlash's block-diffusion drafter with KV injection, block-size and feature ablations | `specdec.train play`: each drafter marks accepted drafts green; DFlash commits **3.05 tokens per verification step**, **1.8× faster** on CPU with identical tokens | token-for-token equality with the plain greedy loop; chi-square on the sampled mode |

Recommended order: 1 → 3 → 9 (pure text, builds directly on the base model), then 2 → 4 → 5
(multimodal, each reusing the previous one's ideas), then 6, then 7 → 8. Module 10 reuses
the Module 2 and 6 encoders and Module 11 uses Module 6's recogniser as its judge, so do those
first. Of the later modules, 13 (attention variants), 16 (quantization) and 18 (speculative
decoding) need only the base model; 12 (CLIP) and 14 (AR image generation)
reuse Module 2's ViT; 15 (VLA) builds on Module 2's VLM and Module 8's BlockWorld; 17 (real
video) puts Module 5's DiT in a learned latent space.

## What the models do

Every clip below is a real run of the released checkpoint; nothing is staged. Each gallery was picked by a script, not by hand: it generates many candidates, scores every one against ground truth or an objective check, keeps the ones that pass, and writes a `showcase.md` next to the GIF with the pass rate and the worst cases. Amber is what went in, green is what came out.

<table>
<tr><td width="50%" valign="top">

**1 · serving engine: six prompts, naive loop vs. the engine, identical tokens**

<img src="modules/01_engine/samples/showcase_gallery.gif" width="100%">

Six prompts, picked by one check that all 16 candidates passed: the engine's greedy tokens equal the naive loop's exactly. One continuous batch serves all six in 0.38 s against 2.56 s one after another (6.8× on an H200; a single request alone gains only 1.3×, because the win is batching). Per-prompt numbers are in [showcase.md](modules/01_engine/samples/showcase.md).

</td><td valign="top">

**2 · vision-language model: caption held-out photos, graded against five human captions**

<img src="modules/02_vlm/samples/showcase_gallery.gif" width="100%">

Six COCO val2017 photos the model never saw, picked by BLEU against the human captions from 200 random images. This is the model's good side: 64 of the 200 reach BLEU-1 0.7, and the unselected draw with its misses is in [samples.md](modules/02_vlm/samples.md).

</td></tr>
<tr><td valign="top">

**3 · diffusion LM: text appears by denoising, not left to right**

<img src="modules/03_dlm/samples/showcase_gallery.gif" width="100%">

Four continuations and four fill-in-the-middle sentences, denoised in parallel from all-[MASK] (grey) to text (green) in 32 steps; for a hole the model tries 1 to 6 masks and keeps the lowest exact NLL bound. About half of 90 candidates passed the three objective checks (TinyStories vocabulary, low NLL bound, no doubled word or stray capital); pass rates and the worst outputs are in [showcase.md](modules/03_dlm/samples/showcase.md).

</td><td valign="top">

**4 · text + image → image: inpaint and colorize held-out photos, scored against the real pixels**

<img src="modules/04_imggen/samples/showcase_gallery.gif" width="100%">

Eight COCO val images picked by score from 64 photos × 2 seeds: what the model sees (amber), x_t over the 50 Euler steps (green), and the real photo. Inpainting beats mean fill on 95 of the 124 non-trivial holes (77%) and colorization beats the grey copy on only 29 of 120 colour photos (24%); the worst cases are in [showcase.md](modules/04_imggen/samples/showcase.md).

**5 · text + first frame → video: model on the left, exact simulator on the right**

<img src="modules/05_video/samples/showcase_gallery.gif" width="100%">

Eight clips picked from 66 (22 captions × 3 seeds) by distance to the exact simulator. All 48 single-digit clips moved in the direction the caption asked, the kept ones within 49–55 dB of the true future; two-digit clips are harder (19–23 dB).

</td></tr>
<tr><td valign="top">

**6 · speech: recognise held-out recordings, and say a sentence then read it back**

<img src="modules/06_speech/samples/showcase_gallery.gif" width="100%">

Four held-out LJSpeech recordings transcribed by the CTC recogniser (top) and four sentences that survive text → TTS mel → Griffin-Lim → ASR intact (bottom), all WER 0 by selection. Over everything, the recogniser gets 30 of 64 clips exactly right (5.7% WER on all 504) and the round trip only 4 of 50 exactly (corpus WER 23.6% in this draw, 20.9% in the released eval); every candidate is in [showcase.md](modules/06_speech/samples/showcase.md).

</td><td valign="top">

**7 · JEPA world model: plan in imagination, then act**

<img src="modules/07_jepa/results/showcase_gallery.gif" width="100%">

Six random start–goal pairs at BFS distance 1 to 6: the planner searches action sequences in the learned latent space, the plan runs open-loop in the exact simulator, and the imagined state (left) matches the true one (right) at every step. Over 60 trials the plan reaches the goal 83% of the time (100% up to distance 4, 30% at distance 6; 76% on the 100-trial eval in the table below); the failures are in [showcase.md](modules/07_jepa/results/showcase.md).

</td></tr>
<tr><td valign="top">

**8 · decision models: four policies on six mazes, graded against breadth-first search**

<img src="modules/08_decision/results/showcase_gallery.gif" width="100%">

Behaviour cloning, Decision Transformer, flow policy and the CEM planner step in sync on six held-out start–goal pairs, farther apart down the page. Over 48 random pairs BC reaches the goal every time, the DT 46 times, the flow policy 42, the planner 24; the two failure tiles are kept on purpose and the full table is in [showcase.md](modules/08_decision/results/showcase.md).

</td><td valign="top">

**9 · mixture of experts: which expert gets each token?**

<img src="modules/09_moe/results/showcase_gallery.gif" width="100%">

Six TinyStories prompts continued by the upcycled 8-expert top-2 MoE, showing which two experts each token went to at every layer and each expert's running share of the load. 23 of 36 sampled continuations passed a repetition and vocabulary check (the matched dense model 25 of 36); routing stays near uniform over a batch, yet a 40-token story often leaves an expert idle. Scores and the worst rejects are in [showcase.md](modules/09_moe/results/showcase.md).

</td></tr>
<tr><td valign="top">

**10 · omni-modal LM: a spoken caption and a photo go in, a verdict comes out**

<img src="modules/10_omni/samples/showcase_gallery.gif" width="100%">

Eight held-out Flickr8k pairs, half of them deliberately mismatched: one checkpoint transcribes the speech, captions the photo and says whether the two go together, with the truth alongside. Over 120 candidates the verdict was right 83% of the time and 63 transcripts were exact; neither modality alone can answer (50%). Worst cases are in [showcase.md](modules/10_omni/samples/showcase.md).

</td><td valign="top">

**11 · speech in, speech out: a codec you trained, then a Transformer over its tokens**

<img src="modules/11_audio/samples/showcase_gallery.gif" width="100%">

Judged by Module 6's recogniser on held-out clips: four codec round trips whose transcript survives 4 kbps unchanged (28 of 48 do), each shown again at 0.5 kbps, and the four speech continuations with the most real words out of 80. The continuations are real words in LJSpeech's register, not sentences (valid-word rate 0.62 over these 80 clips; 0.64 on the 36-clip eval); text-to-speech from codec tokens is this module's documented negative. Details in [showcase.md](modules/11_audio/samples/showcase.md).

</td></tr>
<tr><td valign="top">

**12 · CLIP / SigLIP: one sentence finds its photo among 5,000 it never saw**

<img src="modules/12_clip/samples/showcase_gallery.gif" width="100%">

Given only a sentence, the dual encoder finds its photo among 5,000 held-out COCO images: the amber query, the top-3 by cosine similarity, and the caption's own image outlined. The eight shown sample the 28 of 400 queries that ranked it first; the full retrieval tables are in [samples.md](modules/12_clip/samples.md).

</td><td valign="top">

**13 · attention variants: six ways to mix tokens, one prompt, one seed**

<img src="modules/13_attn/results/showcase_gallery.gif" width="100%">

Full attention, grouped-query, DeepSeek's latent attention, a 64-token sliding window, Gated DeltaNet and Qwen3-Next's 3:1 hybrid, all trained with one recipe on TinyStories. Each tile shows the variant's val loss and the bytes it must cache per token as a fraction of MHA's; the recurrent layers keep a fixed state and still read best here. Pass rates of a vocabulary and repetition check (23–29 of 36 per variant) are in [showcase.md](modules/13_attn/results/showcase.md).

</td></tr>
<tr><td valign="top">

**14 · autoregressive image generation: a caption becomes 256 VQ tokens, decoded left to right, top to bottom**

<img src="modules/14_arimg/samples/showcase_gallery.gif" width="100%">

Eight held-out COCO captions, kept only when Module 2's VLM captions the sample with the prompt's main noun (20 of 120 pass, against a 35% ceiling for the real photos of the same captions at 64 px and 2% chance). Colour and layout follow the caption, objects are blobs more often than not, and the generation-only checkpoint beats the shared one at this scale, which is the module's lesson about Janus-style sharing. Details in [showcase.md](modules/14_arimg/samples/showcase.md).

</td><td valign="top">

**15 · vision-language-action: two robot-policy heads on one small VLM, playing BlockWorld from pixels**

<img src="modules/15_vla/results/showcase_gallery.gif" width="100%">

Left, OpenVLA-style action tokens with OFT parallel decoding; right, a π0-style flow-matching action expert, on held-out scenes: a plain and a paraphrased instruction, then two scenes with two coloured squares where only the instruction decides the goal. Both heads walk the BFS-optimal path; on the two-square scenes the vision-only baseline picks the wrong square half the time; the bottom-right cell is the flow head's one failure out of 128 scenes, kept on purpose. Scores in [showcase.md](modules/15_vla/results/showcase.md).

</td></tr>
<tr><td valign="top">

**16 · quantization: the same model in fp16, int8, FP8 and int4, every differing token marked**

<img src="modules/16_quant/results/showcase_gallery.gif" width="100%">

Six TinyStories prompts continued greedily by the base model and by its int8, int4-g128 GPTQ and FP8 W8A8 copies, with every token that differs from the base model marked in red. int8 changes the loss by 0.0002 nats yet rewrites one story in five, FP8 W8A8 costs 0.005 nats and rewrites three in five, int4 cuts the model to 17 MB and rewrites seven in eight, usually into an equally well-formed story (69% pass the text checks, the base model 72%). Details in [showcase.md](modules/16_quant/results/showcase.md).

</td><td valign="top">

**17 · real video: a held-out first frame and a caption become 4 seconds of motion, next to what really happened**

<img src="modules/17_rvideo/samples/showcase_gallery.gif" width="100%">

Module 5's video DiT moved onto real UCF-101 clips, working in the 9×16×16 latent (8 channels) of a 3-D causal VAE trained from scratch. From one held-out first frame and a caption it samples 4 s of motion that an in-repo action classifier labels correctly 51% of the time on 512 held-out clips (real clips 52%); 42% of the 160 gallery candidates passed every check with the class in the judge's top 5 (26% with strict top-1), see [showcase.md](modules/17_rvideo/samples/showcase.md).

</td></tr>
<tr><td valign="top">

**18 · speculative decoding: a 7M block drafter proposes 15 tokens at once, the frozen LM verifies them in one forward**

<img src="modules/18_specdec/results/showcase_gallery.gif" width="100%">

Two TinyStories openings decoded by the released base LM with its DFlash drafter: each frame is one verification step, the dim block is the 15-token proposal, green what the target accepted, red what it rejected, blue the token it supplied itself. The output is identical to the plain greedy loop on all 16 prompts, at 2.98 tokens per step here and 3.05 on the held-out eval (1.8× faster on CPU, 1.55× on an H200 in eager PyTorch); the two shown are the median and the best prompt. Draft LM, Medusa and EAGLE numbers are in [showcase.md](modules/18_specdec/results/showcase.md) and [results.md](modules/18_specdec/results.md).

</td><td valign="top">

**More.** Every module folder has a `samples.md` or `results.md` with the unselected draws and the failure cases we found (Module 1: `samples/showcase.md`). [docs/README.md](docs/README.md) indexes all eighteen handouts with their PDFs.

</td></tr>
</table>

## What you can train

Every run fits on one GPU. Times are wall clock on an H200; smaller GPUs take proportionally longer.

| Module | Data | Train time (one H200) | Result of the released checkpoint |
|---|---|---|---|
| 2 VLM | COCO captions, 224² | 3.0 h in three stages (20k + 3k + 15k steps, 3k anneal) | BLEU-1 0.616 / BLEU-4 0.208 on 5,000 val images; text perplexity kept at 4.2 vs. 3.5 for the base LM |
| 3 Diffusion LM | TinyStories (10k BPE) | 4.3 h / 100k steps (8 layers); 1.5 h for the size-matched 4-layer run | NLL upper bound 1.62 nats/token (size-matched 4-layer 1.78; AR base 1.26 exact); coherent 128-token stories in 32 denoising steps |
| 4 Image gen | COCO at 64² | 3.3 h / 90k steps (30k, then 60k resumed) | colorization PSNR 20.5, inpainting PSNR 22.9 (hole 15.6), text-to-image pixel-FD 1.11 vs. 0.58 real-vs-real |
| 5 Video gen | synthetic Moving-MNIST + text | about 1.5 h / 40k steps | PSNR 35.7 dB vs. the simulator from one frame, direction accuracy 1.00 (chance 0.125) |
| 6 Speech | LJSpeech | 55 min ASR + 34 min TTS | WER 5.7% greedy; TTS → ASR round-trip WER 20.9% |
| 7 JEPA | BlockWorld (synthetic, no download) | 22 min for all stages + 2 min eval | latent rollouts 1.00 / 0.97 decoded accuracy at horizons 1 / 8; CEM planner reaches the goal 76% (random 2%) |
| 8 Decision | BlockWorld | 54 min for all policies and ablations, 12 min per extra seed | over 3 seeds: BC 0.98 ± 0.01, Decision Transformer 0.99 ± 0.01, flow policy 0.92 ± 0.02 success on 100 held-out start/goal pairs (random 0.02) |
| 9 MoE | TinyStories | 2 h for the eight-run sweep | active-matched MoE 1.491 vs. dense 1.538 val loss; aux-loss-free bias balancing matches the aux loss |
| 10 Omni | LJSpeech + COCO + Flickr8k audio captions | 1 h (10 min stage A, 50 min stage B) | WER 8.7% on LJSpeech, BLEU-1 0.613 on COCO, speech-picture match 80% / AUC 0.92 (audio-only or image-only: 50%); text perplexity 4.75 vs. 3.57 base |
| 11 Audio | LJSpeech | 1 h codec + 23 min per speech LM | codec round-trip WER 6.9% at 4 kbps (original 5.7%), 15% at 0.5 kbps; semantic codebook carries 1.5 bits of character information vs. 0.6 without distillation; speech continuation beats the codec-only and random-code baselines on valid-word rate (0.64 vs. 0.54 / 0.41; real speech 0.88) |
| 12 CLIP / SigLIP | COCO captions at 128² (Module 2's tensors) | 1.5 h for the seven-run sweep (CLIP, SigLIP, batch sizes) | text→image R@1 0.082 / image→text R@1 0.101 on 5,000 held-out images (chance 0.0002); CIFAR-10 zero-shot 0.276 from class names (kNN on the same features 0.647, linear probe 0.643); CLIP and SigLIP tie, batch 512 beats 2048 at equal pairs |
| 13 Attention variants | TinyStories | 1.5 h for the eight-run sweep | GDN / hybrid 1.438 vs MHA 1.462 vs GQA-4 1.477 vs MLA 1.478 val loss; MLA caches 2,304 B/token vs MHA 16,384; mean-pooled GQA recovers to 1.491 in 1k steps |
| 14 AR image gen | COCO at 64² (Module 4's tensors) | 1 h tokenizer sweep + 71 min unified + 32 min gen-only | tokenizer 26.0 dB PSNR / 0.853 SSIM at 100% codebook usage; unified 7.54 bits/image token (gen-only 7.38; unigram 9.91); judge main-noun recovery 0.20 (gen-only 0.35, real photos 0.38, chance 0.05); understanding BLEU-1 0.610 vs Module 2's 0.589 on the same 64-px inputs |
| 15 VLA | BlockWorld from pixels | 20 min tokens + 6 min π0 post-training (≈3.7 GPU-h for all ablations) | both released heads 1.00 / 0.99 on two-square scenes with held-out layouts and paraphrases (vision-only 0.43, random 0.02); colour grounding groks after 12–16k steps while position instructions are solved in 1k; the one-stage flow head never acquires it in 20k steps, π0.5's two-stage recipe transfers it in 3k |
| 16 Quantization | the released base LM (TinyStories) and the OWT model; 128 calibration sequences | under 1 h for every format incl. GPTQ/AWQ calibration, QAT and QLoRA | Δ val loss vs fp16: int8 +0.0002, FP8 W8A8 +0.0045, int4-g128 GPTQ +0.017, int4-g32 GPTQ +0.011 (best 4-bit), NVFP4 + GPTQ +0.016, MXFP4 RTN +0.039, per-tensor int8 W8A8 without SmoothQuant +0.34; the Triton W4A16 kernel is 0.5–0.8× cuBLAS fp16 (documented negative) |
| 17 Real video | UCF-101 split 1, 64×64 @ 8 fps, 19.9k train / 4.7k test clips | 3.0 h total (VAE 64 min, judge 23 min, DiT 91 min) | VAE 30.1 dB vs 20.1 dB bilinear; I2V judge top-1 0.51 (real 0.52, chance 0.01), Fréchet distance 4.6 (real-vs-real floor 5.6); T2V top-1 0.34; a 105M DiT trained 60k steps (3.6 h, also released) lifts text-only to 0.67 and I2V to 0.54 |
| 18 Speculative decoding | the released base LM as frozen target; 16.8M tokens of its own sampled continuations (3 min to generate) | 2.3 h for data generation, nine training runs and the GPU bench (DFlash 24 min, EAGLE 8, Medusa 13, draft LM 2) | mean accepted tokens per step τ on 16 held-out openings: DFlash 3.05, EAGLE 2.86, draft LM 2.67, Medusa 1.98, all lossless; DFlash 1.55× on an H200 and 1.78× on CPU vs the plain loop in eager PyTorch (Medusa 1.55×, EAGLE 1.07×, draft LM 0.74× on the GPU); block 8 ties block 16 at 3.07; target features worth +0.28 τ |

The base model is a 4-layer, 512-wide, 22.7M-parameter decoder (16 heads, SwiGLU d_ff 1344,
RoPE, 10k BPE) trained on TinyStories; its checkpoint is in the release so Modules 1, 2, 3,
9, 13 and 16 need no pretraining of your own. To reproduce it (about 40 minutes on one H200):

```bash
D=${NANO_DATA:-data}
python -m nano_everything.core.prepare_tinystories          # download + tokenize, ~5 min on 32 cores
python -m nano_everything.core.train \
    --train_path $D/dlm/tinystories_train_ids.npy --val_path $D/dlm/tinystories_valid_ids.npy \
    --vocab_size 10000 --num_heads 16 --d_ff 1344 --max_steps 20000 --batch_size 64 \
    --checkpoint_dir $D/base/ckpt && mv $D/base/ckpt/step_final.pt $D/base/ckpt/tinystories.pt
```

## How grading works

```
modules/NN_<track>/README.md           the handout (numbered equations, Problem boxes with Deliverables, written problems with answers)
modules/NN_<track>/handout.pdf         the same handout typeset (python scripts/build_pdfs.py)
nano_everything/<track>/skeleton.py    what you implement; each stub has a spec docstring and a step-by-step TODO
nano_everything/<track>/reference.py   full solution; peek after a section passes
nano_everything/<track>/train.py       training / eval CLI; `play` lives here or in <track>/play.py
modules/NN_<track>/test_<track>.py     the grader, one `-k` filter per section
modules/NN_<track>/samples.md|results.md   what the reference produced, with media in samples/ or results/
modules/NN_<track>/make_skeleton.py    regenerates the skeleton from the reference
nano_everything/core/                  shared base: modules.py (CS336 A1 Transformer), paths.py, train.py
```

Tests select the implementation with `<TRACK>_IMPL=skeleton|reference` (the engine uses
`python test_with_impl.py mine --engine skeleton modules/01_engine/test_engine.py`). Each handout ends
with a scoring table so you can keep a grade for yourself.

## Why it is small

- **One data root.** `NANO_DATA` (default `./data`) holds every track's data, runs and
  checkpoints; `scripts/download_checkpoints.sh` fills it.
- **One base model.** Nothing modifies `modules.py`. A ViT is the same blocks without the
  causal mask; a DiT is the same blocks with adaLN; an MoE swaps the FFN.
- **One environment for 7, 8 and 15.** `blockworld.py` is a 190-line deterministic grid world,
  so world-model and decision claims are checked against ground truth.

## Acknowledgements

The base Transformer in `nano_everything/core/modules.py` is adapted from
[Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) (MIT,
Copyright 2025 Stanford University); the handout format is modelled on theirs. The
modules themselves draw on vLLM, SGLang, Qwen-VL, LLaDA/MDLM, DiT and SiT, CogVideoX,
Tacotron, I-JEPA/V-JEPA, Decision Transformer, Diffusion Policy, Switch Transformer,
DeepSeekMoE, Whisper and Qwen2.5-Omni, SoundStream/EnCodec/Mimi, MusicGen and Moshi, CLIP and
SigLIP, DeepSeek-V2's MLA, Gated DeltaNet and Qwen3-Next, GPTQ, AWQ and SmoothQuant, OpenVLA
and π0, ViT-VQGAN, LlamaGen and Janus-Pro, Medusa, EAGLE and DFlash; each handout's appendix
lists the papers for its track.

## License

MIT. See [LICENSE](LICENSE).
