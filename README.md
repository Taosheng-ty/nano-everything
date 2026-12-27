<div align="center">

# nano-everything

**Eighteen modern AI systems, each grown from the same 400-line Transformer. Each one a handout, a test suite, and a model you can actually play with.**

[![tests](https://img.shields.io/badge/tests-501%20passing-brightgreen)](#how-grading-works)
[![python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![gpu](https://img.shields.io/badge/trains%20on-1%20GPU%2C%20hours-orange)](#what-you-can-train)

<img src="docs/hero.gif" alt="the base model and the seventeen modules, each tile playing a real run of its released checkpoint" width="920">

*Every clip is a real run of a released checkpoint: models trained in this repo, on one GPU, in hours. Amber = what went in, green = what came out.* Share-ready 6×3 and 3×6 versions (PNG, GIF, MP4) and a one-minute promo video rendered by `scripts/make_promo.py` from these same clips, in English ([16:9](docs/share/promo.mp4), [9:16](docs/share/promo_en_9x16.mp4)) and Chinese ([16:9](docs/share/promo_zh_16x9.mp4), [9:16](docs/share/promo_zh_9x16.mp4)) with matching cover images (`promo_cover_*.png`) and a QR code for the repo ([qr_repo.png](docs/share/qr_repo.png)) are in [docs/share](docs/share).

</div>

---

Most "build X from scratch" repos give you one system. Most courses give you theory and a
quiz. **nano-everything** is the thing in between: you start from a plain decoder-only
Transformer (the one from Stanford's CS336 Assignment 1, included as `modules.py`) and, module
by module, turn it into a serving engine, a vision-language model, a diffusion language model,
an image and a video generator, a speech recognizer and synthesizer, a JEPA world model,
three kinds of decision model, a mixture-of-experts LM, an omni-modal model that hears and
sees, and a speech-to-speech audio LM built on a neural codec you train yourself.

Each module is a **handout** in the CS336 style (short theory, a problem box with points, a
"Notice" paragraph that tells a researcher what to look at), a **skeleton** whose docstrings
are the spec, a **reference** solution, and a **test file** that grades one `-k` filter per
section. Where an exact oracle exists we use it: the uncached decode loop for the engine, a
deterministic simulator for the video and world-model tracks, a reference library for losses.

And every module ends with **a model you can play with**: a captioner that describes your
photo, a diffusion LM that fills in the middle of a story, a planner that imagines its way
across a grid world, a TTS voice you can transcribe back. The outputs in this README were not
cherry-picked from a large run: they come from the exact checkpoints you can download.

## Quick start

```bash
git clone https://github.com/Taosheng-ty/nano-everything.git && cd nano-everything
uv sync                                    # or: pip install -e .
bash scripts/download_checkpoints.sh       # ~4 GB of model-only weights → data/<track>/ckpt/
python -m pytest modules -q                  # everything graded against the reference solutions
                                           # (CPU-only is fine: ~1 min; GPU tests skip themselves)

# play, no training needed
python -m nano_everything.engine.play chat --prompt "Once upon a time"   # paged KV cache + speculative decoding
python -m nano_everything.vlm.train play --image your_photo.jpg        # caption your own image
python -m nano_everything.dlm.play --text "Tom found a ___ in the garden."  # masked diffusion LM infilling
python -m nano_everything.jepa.play --start 7,0 --goal 4,2             # plan in a learned latent world model
python -m nano_everything.speech.train say --text "the quick brown fox"  # TTS → .wav, then ASR it back
```

To *implement* a module instead of just running it: open `modules/NN_<track>/README.md`, edit
`nano_everything/<track>_skeleton.py`, and run the tests against your code:

```bash
DLM_IMPL=skeleton python -m pytest modules/03_dlm/test_dlm.py -k forward_process
```

**What you need.** Reading, implementing and grading needs only a CPU. Playing with the
released checkpoints runs on CPU too (seconds per request; the serving-engine kernels and
CUDA-graph sections need a GPU). Training your own models needs one NVIDIA GPU; the times
below are on an H200, a 24 GB consumer card is 2-4x slower. Data is downloaded on first use
(TinyStories 2 GB, COCO 2017 at 64-224 px ~6 GB, LJSpeech 2.6 GB, MNIST 50 MB, UCF-101 6.5 GB
for Module 17 only; BlockWorld is synthetic). `NANO_DATA` (default `./data`) is the single root for all of it.

## The modules

| # | Module | You build | You play | Oracle |
|---|---|---|---|---|
| 1 | [LLM serving engine](modules/01_engine/README.md) | paged KV cache, prefix caching, continuous batching, chunked prefill, speculative decoding (n-gram + draft model, rejection sampling), Triton decode + FlashAttention-style prefill kernels, CUDA graphs, FP8 KV, tensor parallel | `engine_play compare`: same text as naive decode, **about 6× faster**, prefix-cache hits on a shared system prompt | bit-exact vs. the uncached loop |
| 2 | [Vision-language model](modules/02_vlm/README.md) | ViT with 2D RoPE, patch merger, M-RoPE, DeepStack, image tokens inside the LM, two-stage training, catastrophic forgetting and the text-mix fix | caption any image; BLEU-1 **0.62** / BLEU-4 0.21 on COCO val | shape/equivalence tests + held-out BLEU |
| 3 | [Diffusion language model](modules/03_dlm/README.md) | masked discrete diffusion (LLaDA/MDLM): forward process, ELBO, bidirectional denoiser, confidence/random remasking samplers, infilling | generate, continue, and **fill in the middle** of TinyStories with a step-count dial | analytic ELBO terms |
| 4 | [Text + image → image](modules/04_imggen/README.md) | flow matching, DiT with adaLN-Zero, in-context image conditioning, classifier-free guidance | colorize, inpaint, and text-to-image at 64×64 on COCO | closed-form flow targets |
| 5 | [Text + image → video](modules/05_video/README.md) | spatio-temporal patches, 3D RoPE, video DiT, first-frame and prefix conditioning | generate 16-frame clips of digits moving as the text says | deterministic Moving-MNIST simulator |
| 6 | [Speech](modules/06_speech/README.md) | mel front end, CTC forward algorithm from scratch, Transformer ASR with SpecAugment, beam search; Tacotron-lite TTS with Griffin-Lim | **WER 5.7%** on LJSpeech; say a sentence, transcribe your own voice | CTC vs. `torch.nn.CTCLoss`, WER |
| 7 | [JEPA world model](modules/07_jepa/README.md) | I-JEPA latent prediction, EMA target encoder, collapse diagnostics, action-conditioned latent dynamics, CEM planning | watch the planner imagine and then execute a path through walls | exact grid dynamics |
| 8 | [Decision models](modules/08_decision/README.md) | behaviour cloning, Decision Transformer with return conditioning, flow-matching policy, planning in the JEPA model, one table for all | pick any start and goal, compare the four policies frame by frame | BFS shortest path |
| 9 | [Mixture of Experts](modules/09_moe/README.md) | top-k routing, grouped dispatch, Switch aux loss, z-loss, DeepSeek's aux-loss-free bias balancing, dense→MoE upcycling, expert parallel all-to-all | generate from the MoE and print which experts each token went to | dense baseline at equal FLOPs |
| 10 | [Omni-modal LM: hear and see](modules/10_omni/README.md) | Whisper-style audio encoder at 25 tokens/s, audio and image tokens behind boundary tokens in one stream, TMRoPE (one clock for audio and video), two-stage recipe that keeps the text model intact | one checkpoint transcribes speech (WER 8.7%), captions photos, and answers "does this spoken caption match this picture?" (80% on real crowd-sourced recordings) | text path bit-exact with the base LM; Module 2 and 6 encoders reused exactly |
| 11 | [Speech in, speech out: neural codec + audio LM](modules/11_audio/README.md) | SoundStream/EnCodec causal conv codec at 50 Hz, residual VQ with EMA codebooks and dead-code reset, quantizer dropout, multi-scale mel loss, Mimi's semantic codebook distilled from the ASR encoder, MusicGen delay pattern, one Transformer over text + 8 code streams (VALL-E prefix TTS, Moshi inner monologue) | round-trip your own speech at 4 / 2 / 1 / 0.5 kbps and hear what each codebook adds; continue a 2-second speech prompt in speech while the model writes down what it is saying | codec judged by Module 6's recogniser (WER before vs. after); every audio claim comes with a WER |
| 12 | [Contrastive vision-language pretraining: CLIP and SigLIP](modules/12_clip/README.md) | dual encoder on a shared unit sphere (Module 2's ViT with a SigLIP attention-pool head, the base LM pooled at EOT), learnable temperature, CLIP symmetric InfoNCE and the SigLIP sigmoid loss, the batch-size experiment, COCO retrieval and zero-shot classification with prompt templates against kNN and linear-probe baselines | type any caption and get the top-5 held-out COCO images; drop in a photo and get its nearest captions; name a few classes and get zero-shot probabilities (CIFAR-10 **0.28** from names alone vs 0.10 chance) | ranks against the caption's own image on 5k held-out images; random-init and label-using baselines in every table |
| 13 | [Attention variants](modules/13_attn/README.md) | GQA with MHA→GQA mean-pool conversion, MLA with decoupled RoPE and the absorbed inference path, sliding-window attention with a rolling cache, Gated DeltaNet (sequential, chunked WY form, decode step), Qwen3-Next's 3:1 hybrid, inference-cache accounting | `attn_train compare`: six variants continue one prompt through their own caches; MLA at **1/7 of MHA's cache** at equal loss, Gated DeltaNet at **0.023 nats lower loss with a fixed 0.55 MiB state** | GQA bit-exact vs. the base MHA; absorbed MLA = naive MLA; chunked delta rule = sequential recurrence |
| 14 | [Autoregressive image generation: VQ tokenizer + Janus-style unified model](modules/14_arimg/README.md) | l2-normalised low-dim VQ codebook with EMA and dead-code reset (ViT-VQGAN/LlamaGen), conv tokenizer at f=4, image codes as LM tokens with 2-D rotary positions, classifier-free guidance on logits, KV-cached raster decode, Janus-Pro decoupling (frozen ViT for understanding, VQ codes for generation, one shared LM, two heads) | write a 64×64 image token by token from a caption and watch it fill in; caption a photo with the same model; VQ round-trip any image | codebook arithmetic by hand, text path bit-exact with the base LM, KV cache vs full forward; every generation score next to a real-photo ceiling and a shuffled-prompt chance row |
| 15 | [Vision-Language-Action](modules/15_vla/README.md) | OpenVLA-style action tokens appended to the VLM vocabulary with loss on actions only, action chunking, OpenVLA-OFT parallel decoding, a π0-style flow-matching action expert attending into the VLM's per-layer keys/values, π0.5's two-stage recipe (tokens first, flow post-training) | type any instruction ("go to the green square", "step onto the orange block", "row 6 column 2") on a two-square scene and watch both heads decode chunks and walk, graded against BFS in the exact simulator | BFS oracle, Module 8's state policy handed the target, a vision-only twin, random |
| 16 | [Quantization](modules/16_quant/README.md) | FP8 W8A8 through `torch._scaled_mm`, weight-only int4 with GPTQ (Hessian-compensated rounding) and AWQ (salient-channel scaling), int8 W8A8 with SmoothQuant, bit-faithful MXFP4 and NVFP4 (e2m1 with e8m0 / e4m3 block scales), int8 / fp8 KV cache, QAT with a straight-through estimator and QLoRA on NF4, a Triton W4A16 kernel | `quant_train play`: the fp16 model and its 2.7× smaller int4 copy answer the same prompt side by side with every differing token highlighted; FP8 W8A8 costs **0.005 nats** with no calibration, NVFP4 + GPTQ beats int4-g128 at 4.5 bits, MXFP4 with plain rounding does not | fixed-batch val loss vs. fp16, greedy agreement, `x @ dequant(W)ᵀ` for the kernel |
| 17 | [Real video in a 3-D causal VAE latent](modules/17_rvideo/README.md) | 3-D causal VAE (causal convs, 4x/4x, first frame alone), latent DiT reusing Module 5, action-classifier judge, Fréchet distance and baselines | give a held-out UCF-101 first frame + "a person surfing" and get 4 s of motion the judge labels correctly 51% of the time (real clips 52%) | judge + Fréchet distance vs real, repeat-first-frame and same-class baselines |
| 18 | [Speculative decoding](modules/18_specdec/README.md) | the Leviathan/Chen rejection rule with cache rollback, an independent draft LM, Medusa heads, EAGLE's feature drafter with input fusion, DFlash's block-diffusion drafter with KV injection of the target's hidden states, block-size and feature ablations | `specdec_train play`: the frozen base LM decodes with each drafter and marks accepted drafts green; DFlash commits **3.05 tokens per verification step** and runs **1.8× faster** than the plain loop on CPU with identical tokens | token-for-token equality with the plain greedy loop; chi-square on the sampled-mode distribution; every $\tau$ next to its wall-clock |

Recommended order: 1 → 3 → 9 (pure text, builds directly on the base model), then 2 → 4 → 5
(multimodal, each reusing the previous one's ideas), then 6, then 7 → 8. Modules 10 and 11
reuse the Module 2 and Module 6 encoders, so do those first. Of the later modules, 13 (attention
variants) and 16 (quantization) need only the base model; 12 (CLIP) and 14 (AR image generation)
reuse Module 2's ViT; 15 (VLA) builds on Module 2's VLM and Module 8's BlockWorld; 17 (real
video) puts Module 5's DiT in a learned latent space.

## What the models do

Every clip below is a real run of the released checkpoint; nothing is staged. Each gallery was picked by a script, not by hand: it generates many candidates, scores every one against ground truth or an objective check, keeps the ones that pass, and writes a `showcase.md` next to the GIF with the pass rate and the worst cases. Amber is what went in, green is what came out.

<table>
<tr><td width="50%" valign="top">

**1 · serving engine: six prompts, naive loop vs. the engine, identical tokens**

<img src="modules/01_engine/samples/showcase_gallery.gif" width="100%">

Six prompts chosen from 16 by one check that all 16 passed: the engine's greedy tokens equal the naive decode loop's exactly. The engine serves all six in one continuous batch in 0.38 s while the naive loop takes them one after another in 2.56 s (6.8× on one H200). A single request alone gains only about 1.3×, because on a 4-layer model both loops are launch-bound and the win is batching. Tokens appear at their measured times, replayed at half speed. Per-prompt numbers are in [engine_samples/showcase.md](modules/01_engine/samples/showcase.md).

</td><td valign="top">

**2 · vision-language model: caption held-out photos, graded against five human captions**

<img src="modules/02_vlm/samples/showcase_gallery.gif" width="100%">

Six COCO val2017 photos the model never saw, chosen by metric rather than by eye: 200 random images were captioned greedily, scored against their human references with BLEU, and the six best well-formed captions kept. That is the model's good side; 64 of the 200 reach BLEU-1 0.7, and the unselected draw with its misses is in [vlm_samples.md](modules/02_vlm/samples.md).

</td></tr>
<tr><td valign="top">

**3 · diffusion LM: text appears by denoising, not left to right**

<img src="modules/03_dlm/samples/showcase_gallery.gif" width="100%">

Four continuations and four fill-in-the-middle sentences, each denoised in parallel from all-[MASK] (grey) to text (green) in 32 steps. For a hole the model tries 1 to 6 masks and keeps the length with the lowest exact NLL bound. Every example passed three objective checks (all words occur in TinyStories, the model's own NLL bound is low, no doubled word or stray capital); about half of 90 candidates did. Pass rates and the worst outputs are in [dlm_samples/showcase.md](modules/03_dlm/samples/showcase.md).

</td><td valign="top">

**4 · text + image → image: inpaint and colorize held-out photos, scored against the real pixels**

<img src="modules/04_imggen/samples/showcase_gallery.gif" width="100%">

Eight COCO val images chosen by score, not by eye: 64 photos × 2 seeds were inpainted and colorized and every sample was scored against the true pixels. Each tile shows what the model sees (amber), x_t over the 50 Euler steps (green) and the real photo. Over all 256 samples inpainting beats mean fill 77% of the time and colorization beats the gray copy only 24% of the time; the worst cases are in [imggen_samples/showcase.md](modules/04_imggen/samples/showcase.md).

**5 · text + first frame → video: model on the left, exact simulator on the right**

<img src="modules/05_video/samples/showcase_gallery.gif" width="100%">

Eight clips picked by an objective test, not by eye: the script runs 66 captions through the checkpoint and keeps the clips closest to the simulator. All 48 single-digit clips moved in the direction the caption asked; the kept ones are within 49–55 dB of the exact future. Two-digit clips are harder (19–23 dB).

</td></tr>
<tr><td valign="top">

**6 · speech: recognise held-out recordings, and say a sentence then read it back**

<img src="modules/06_speech/samples/showcase_gallery.gif" width="100%">

Eight held-out LJSpeech examples scored by word error rate against the known text: four recordings transcribed by the CTC recogniser (top), and four sentences that survive text → TTS mel → Griffin-Lim → ASR intact (bottom). Every example shown has WER 0 by selection: the recogniser gets 30 of 64 held-out clips exactly right (5.7% WER over all 504), the round trip only 4 of 50 (20.9% WER). Every candidate and the worst cases are in [speech_samples/showcase.md](modules/06_speech/samples/showcase.md).

</td><td valign="top">

**7 · JEPA world model: plan in imagination, then act**

<img src="modules/07_jepa/results/showcase_gallery.gif" width="100%">

Six random start–goal pairs at BFS distance 1 to 6. The planner searches action sequences in the learned latent space and the plan is executed open-loop in the exact simulator; the imagined state (left) matches the true one (right) at every step and each goal is reached in the optimal number of steps. Over 60 random trials the plan reaches the goal 83% of the time (100% up to distance 4, 30% at distance 6); the failures are in [jepa_results/showcase.md](modules/07_jepa/results/showcase.md).

</td></tr>
<tr><td valign="top">

**8 · decision models: four policies on six mazes, graded against breadth-first search**

<img src="modules/08_decision/results/showcase_gallery.gif" width="100%">

Behaviour cloning, Decision Transformer, flow policy and the CEM planner step in sync on six held-out start–goal pairs, farther apart down the page. Picked by fixed rules from 48 random pairs: over all 48, BC reaches the goal every time, the DT 46 times, the flow policy 42, the planner 24 and never beyond 10 steps. The two failure tiles are kept on purpose; the full table is in [decision_results/showcase.md](modules/08_decision/results/showcase.md).

</td><td valign="top">

**9 · mixture of experts: which expert gets each token?**

<img src="modules/09_moe/results/showcase_gallery.gif" width="100%">

Six TinyStories prompts continued by the upcycled 8-expert top-2 MoE, with the two experts each token was routed to at every layer and each expert's running share of the load. Picked by an objective filter: 23 of 36 sampled continuations passed a repeated-3-gram and vocabulary check (the matched dense model passed 25 of 36). Routing stays near the uniform 25% per layer, but a 40-token story often leaves an expert idle, because the aux loss balances a batch, not a sequence. Scores and the worst rejects are in [moe_results/showcase.md](modules/09_moe/results/showcase.md).

</td></tr>
<tr><td valign="top">

**10 · omni-modal LM: a spoken caption and a photo go in, a verdict comes out**

<img src="modules/10_omni/samples/showcase_gallery.gif" width="100%">

Eight held-out Flickr8k pairs, half of them deliberately mismatched. One checkpoint transcribes the speech, captions the photo and says whether the two go together, with the truth alongside. Filtered objectively from 120 candidates (right and confident verdict, transcript WER at most 0.15, caption words mostly in the references); over all 120 the verdict was right 83% of the time and 63 transcripts were exact. Neither modality alone can answer (50%). Worst cases are in [omni_samples/showcase.md](modules/10_omni/samples/showcase.md).

</td><td valign="top">

**11 · speech in, speech out: a codec you trained, then a Transformer over its tokens**

<img src="modules/11_audio/samples/showcase_gallery.gif" width="100%">

Judged by Module 6's recogniser on held-out clips: four codec round trips whose transcript survives 4 kbps unchanged (28 of 48 do), each shown again at 0.5 kbps, and the four speech continuations with the most real words out of 80. The model's own monologue, what the recogniser hears, and what the reader actually said next are shown together. The continuations are real words in LJSpeech's register, not sentences (mean valid-word rate 0.62). Text-to-speech from codec tokens is this module's documented negative; the handout reports exactly how far a 4-layer model gets on 24 hours of audio. Details in [audio_samples/showcase.md](modules/11_audio/samples/showcase.md).

</td></tr>
<tr><td valign="top">

**12 · CLIP / SigLIP: one sentence finds its photo among 5,000 it never saw**

<img src="modules/12_clip/samples/showcase_gallery.gif" width="100%">

Module 12 asks the dual encoder, given only a sentence, to find the one matching photo among 5,000 held-out COCO images. The amber query is a held-out caption, the green row is the top-3 by cosine similarity, and the outlined image is the caption's own. The eight shown are an objective sample of the 28 of 400 queries that ranked it first; the full retrieval tables are in [clip_samples.md](modules/12_clip/samples.md).

</td><td valign="top">

**13 · attention variants: six ways to mix tokens, one prompt, one seed**

<img src="modules/13_attn/results/showcase_gallery.gif" width="100%">

Full attention, grouped-query, DeepSeek's latent attention, a 64-token sliding window, Gated DeltaNet, and Qwen3-Next's 3:1 hybrid, all trained with the same recipe on TinyStories. Each tile shows the variant's validation loss and the bytes it must cache per token as a fraction of MHA's; the recurrent layers keep a fixed state and still read best here. Pass rates of a vocabulary and repetition check (23–29 of 36 per variant) are in [attn_results/showcase.md](modules/13_attn/results/showcase.md).

</td></tr>
<tr><td valign="top">

**14 · autoregressive image generation: a caption becomes 256 VQ tokens, decoded left to right, top to bottom**

<img src="modules/14_arimg/samples/showcase_gallery.gif" width="100%">

Eight held-out COCO captions chosen by score, not by eye: 168 prompts were drawn, each sample was captioned by Module 2's VLM and kept only if the judge's caption contains the prompt's main noun (20 of 120 val captions pass, against a 35% ceiling for real 64-px photos and 2% chance). Colour and layout come from the caption; objects are blobs more often than not, and the generation-only checkpoint does better than the shared one at this scale, which is the module's lesson about Janus-style sharing. Details in [arimg_samples/showcase.md](modules/14_arimg/samples/showcase.md).

</td><td valign="top">

**15 · vision-language-action: two robot-policy heads on one small VLM, playing BlockWorld from pixels**

<img src="modules/15_vla/results/showcase_gallery.gif" width="100%">

Left, OpenVLA-style action tokens with OFT parallel decoding; right, a π0-style flow-matching action expert. Each cell is a held-out scene with two coloured squares, so only the instruction decides which one is the goal; both models walk the BFS-optimal path to the instructed square, and the vision-only baseline is at chance. The bottom-right cell is the flow head's one failure out of 128 scenes, kept on purpose. Scores in [vla_results/showcase.md](modules/15_vla/results/showcase.md).

</td></tr>
<tr><td valign="top">

**16 · quantization: the same model in fp16, int8, FP8 and int4, every differing token marked**

<img src="modules/16_quant/results/showcase_gallery.gif" width="100%">

Six TinyStories prompts continued greedily by the fp16 base model and by its int8, int4-g128 GPTQ and FP8 W8A8 copies, with every token that differs from fp16 marked in red. int8 halves the model and changes the loss by 0.0002 nats yet still rewrites one story in five; FP8 weights and activations, the serving default on Hopper, cost 0.005 nats with no calibration and rewrite three in five; int4 cuts the model to 17 MB and rewrites seven in eight, almost always into an equally well-formed story. The tags give the numbers that matter for serving: bytes, Δ loss, and batch-1 decode speed under CUDA graphs. Details in [quant_results/showcase.md](modules/16_quant/results/showcase.md).

</td><td valign="top">

**17 · real video: a held-out first frame and a caption become 4 seconds of motion, next to what really happened**

<img src="modules/17_rvideo/samples/showcase_gallery.gif" width="100%">

Module 17 takes Module 5's video DiT off Moving-MNIST and onto real UCF-101 clips, compressing 33 frames of 64×64 video into a 9×16×16×8 latent with a 3-D causal VAE trained from scratch. From one held-out first frame and a caption it samples 4 s of motion that an in-repo action classifier labels correctly 51% of the time, the same as real clips; the last row is text only. The handout grades it against repeat-first-frame and same-class baselines rather than claiming an FVD number; 42% of 160 candidates passed every check, see [rvideo_samples/showcase.md](modules/17_rvideo/samples/showcase.md).

</td></tr>
<tr><td valign="top">

**18 · speculative decoding: a 7M block drafter proposes 15 tokens at once, the frozen LM verifies them in one forward**

<img src="modules/18_specdec/results/showcase_gallery.gif" width="100%">

Two TinyStories openings decoded by the released base LM with its DFlash drafter: every frame is one verification step, the dim block is the drafter's 15-token proposal, green is what the target accepted, red what it rejected and blue the token the target supplied itself. The output is identical to the plain greedy loop on all 16 prompts (3.05 tokens per step on average, 1.8× faster on CPU and 1.55× on an H200 in eager PyTorch); the two shown are the median and the best prompt, not a hand pick. Draft LM, Medusa and EAGLE numbers for the same target are in [specdec_results/showcase.md](modules/18_specdec/results/showcase.md) and [specdec_results.md](modules/18_specdec/results.md).

</td><td valign="top">

</td></tr>
</table>

More samples, with the failure cases we found: `modules/NN_<track>/samples.md` and `modules/NN_<track>/results.md`.

## What you can train

Every run fits on one GPU. Times are wall clock on an H200; smaller GPUs take proportionally longer.

| Module | Data | Train time (one H200) | Result of the released checkpoint |
|---|---|---|---|
| 2 VLM | COCO captions, 224² | 1.7 h (15k steps + 3k anneal) | BLEU-1 0.616 / BLEU-4 0.208 on 5,000 val images; text perplexity kept at 4.2 vs. 3.5 for the base LM |
| 3 Diffusion LM | TinyStories (10k BPE) | 4.3 h / 100k steps (8 layers); 1.5 h for the size-matched 4-layer run | NLL upper bound 1.62 nats/token (size-matched 4-layer 1.78; AR base 1.26 exact); coherent 128-token stories in 32 denoising steps |
| 4 Image gen | COCO at 64² | 2 h / 90k steps | colorization PSNR 20.5, inpainting PSNR 22.9 (hole 15.6), text-to-image pixel-FD 1.11 vs. 0.58 real-vs-real |
| 5 Video gen | synthetic Moving-MNIST + text | 1.2 h / 40k steps | PSNR 35.7 dB vs. the simulator from one frame, direction accuracy 1.00 (chance 0.125) |
| 6 Speech | LJSpeech | 55 min ASR + 34 min TTS | WER 5.7% greedy; TTS → ASR round-trip WER 20.9% |
| 7 JEPA | BlockWorld (synthetic, no download) | 24 min for all stages | latent rollouts 1.00 / 0.97 decoded accuracy at horizons 1 / 8; CEM planner reaches the goal 76% (random 2%) |
| 8 Decision | BlockWorld | 54 min for all policies and ablations, 12 min per extra seed | over 3 seeds: BC 0.98 ± 0.01, Decision Transformer 0.99 ± 0.01, flow policy 0.92 ± 0.02 success on 100 held-out start/goal pairs (random 0.02) |
| 9 MoE | TinyStories | 2 h for the eight-run sweep | active-matched MoE 1.491 vs. dense 1.538 val loss; aux-loss-free bias balancing matches the aux loss |
| 10 Omni | LJSpeech + COCO + Flickr8k audio captions | 1 h (10 min stage A, 50 min stage B) | WER 8.7% on LJSpeech, BLEU-1 0.613 on COCO, speech-picture match 80% / AUC 0.92 (audio-only or image-only: 50%); text perplexity 4.75 vs. 3.57 base |
| 11 Audio | LJSpeech | 1 h codec + 40 min audio LMs | codec round-trip WER 6.9% at 4 kbps (original 5.7%), 15% at 0.5 kbps; semantic codebook carries 1.5 bits of character information vs. 0.6 without distillation; speech continuation beats the codec-only and random-code baselines on valid-word rate (0.64 vs. 0.54 / 0.41; real speech 0.88) |
| 12 CLIP / SigLIP | COCO captions at 128² (Module 2's tensors) | 1.5 h for the seven-run sweep (CLIP, SigLIP, batch sizes) | text→image R@1 0.082 / image→text R@1 0.101 on 5,000 held-out images (chance 0.0002); CIFAR-10 zero-shot 0.276 from class names (kNN on the same features 0.647, linear probe 0.643); CLIP and SigLIP tie, batch 512 beats 2048 at equal pairs |
| 13 Attention variants | TinyStories | 1.5 h for the eight-run sweep | GDN / hybrid 1.438 vs MHA 1.462 vs GQA-4 1.477 vs MLA 1.478 val loss; MLA caches 2,304 B/token vs MHA 16,384; mean-pooled GQA recovers to 1.491 in 1k steps |
| 14 AR image gen | COCO at 64² (Module 4's tensors) | 1 h tokenizer sweep + 71 min unified + 32 min gen-only | tokenizer 26.0 dB PSNR / 0.853 SSIM at 100% codebook usage; unified 7.54 bits/image token (gen-only 7.38; unigram 9.91); judge main-noun recovery 0.20 (gen-only 0.35, real photos 0.38, chance 0.05); understanding BLEU-1 0.610 vs Module 2's 0.589 on the same 64-px inputs |
| 15 VLA | BlockWorld from pixels | 20 min tokens + 6 min π0 post-training (≈3.7 GPU-h for all ablations) | both released heads 1.00 / 0.99 on two-square scenes with held-out layouts and paraphrases (vision-only 0.43, random 0.02); colour grounding groks after 12–16k steps while position instructions are solved in 1k; the one-stage flow head never acquires it in 20k steps, π0.5's two-stage recipe transfers it in 3k |
| 16 Quantization | the released base LM (TinyStories) and the OWT model; 128 calibration sequences | under 1 h for every format incl. GPTQ/AWQ calibration, QAT and QLoRA | Δ val loss vs fp16: int8 +0.0002, FP8 W8A8 +0.0045, int4-g128 GPTQ +0.017, NVFP4 + GPTQ +0.016 (best 4-bit), MXFP4 RTN +0.039, per-tensor int8 W8A8 without SmoothQuant +0.34; the Triton W4A16 kernel is 0.5–0.8× cuBLAS fp16 (documented negative) |
| 17 Real video | UCF-101 split 1, 64×64 @ 8 fps, 19.9k train / 4.7k test clips | 3.0 h total (VAE 64 min, judge 23 min, DiT 91 min) | VAE 30.1 dB vs 20.1 dB bilinear; I2V judge top-1 0.51 (real 0.52, chance 0.01), Fréchet distance 4.6 (real-vs-real floor 5.6); T2V top-1 0.34; a 105M DiT trained 60k steps (3.6 h, also released) lifts text-only to 0.67 and I2V to 0.54 |
| 18 Speculative decoding | the released base LM as frozen target; 16.8M tokens of its own sampled continuations (3 min to generate) | 2.3 h for eight drafters and both benches (DFlash 24 min, EAGLE 8, Medusa 13, draft LM 2) | $\tau$ on 16 held-out openings: DFlash 3.05, EAGLE 2.86, draft LM 2.67, Medusa 1.98, all lossless; DFlash 1.55× on an H200 and 1.78× on CPU vs the plain loop in eager PyTorch (Medusa 1.55×, EAGLE 1.07×, draft LM 0.74× on the GPU); block 8 ties block 16 at 3.07; target features worth +0.28 $\tau$ |

The base model is a 4-layer, 512-wide, 22.7M-parameter decoder (16 heads, SwiGLU d_ff 1344,
RoPE, 10k BPE) trained on TinyStories; its checkpoint is in the release so Modules 1, 2, 3,
9, 13 and 16 need no pretraining of your own. To reproduce it (about 40 minutes on one H200):

```bash
python -m nano_everything.core.prepare_tinystories          # download + tokenize, ~5 min on 32 cores
python -m nano_everything.core.train \
    --train_path data/dlm/tinystories_train_ids.npy --val_path data/dlm/tinystories_valid_ids.npy \
    --vocab_size 10000 --num_heads 16 --d_ff 1344 --max_steps 20000 --batch_size 64 \
    --checkpoint_dir data/base/ckpt && mv data/base/ckpt/step_final.pt data/base/ckpt/tinystories.pt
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
- **One environment for 7 and 8.** `blockworld.py` is a 150-line deterministic grid world,
  so world-model and decision claims are checked against ground truth, not vibes.

## Acknowledgements

The base Transformer in `nano_everything/core/modules.py` is adapted from
[Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) (MIT,
Copyright 2025 Stanford University); the handout format is modelled on theirs. The
modules themselves draw on vLLM, SGLang, Qwen-VL, LLaDA/MDLM, DiT and SiT, CogVideoX,
Tacotron, I-JEPA/V-JEPA, Decision Transformer, Diffusion Policy, Switch Transformer,
DeepSeekMoE, Whisper and Qwen2.5-Omni, SoundStream/EnCodec/Mimi, MusicGen and Moshi; each
handout's appendix lists the papers for its track.

## License

MIT. See [LICENSE](LICENSE).
