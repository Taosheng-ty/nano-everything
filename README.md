<div align="center">

# nano-everything

**Eleven modern AI systems, each grown from the same 400-line Transformer. Each one a handout, a test suite, and a model you can actually play with.**

[![tests](https://img.shields.io/badge/tests-331%20passing-brightgreen)](#how-grading-works)
[![python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![gpu](https://img.shields.io/badge/trains%20on-1%20GPU%2C%20hours-orange)](#what-you-can-train)

<img src="docs/hero.gif" alt="the base model and the eleven modules, each tile playing a real run of its released checkpoint" width="920">

*Every clip is a real run of a released checkpoint: models trained in this repo, on one GPU, in hours. Amber = what went in, green = what came out.*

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
bash scripts/download_checkpoints.sh       # ~2 GB of model-only weights → data/<track>/ckpt/
python -m pytest tests -q                  # everything graded against the reference solutions
                                           # (CPU-only is fine: ~1 min; GPU tests skip themselves)

# play, no training needed
python -m nano_everything.engine_play chat --prompt "Once upon a time"   # paged KV cache + speculative decoding
python -m nano_everything.vlm_train play --image your_photo.jpg        # caption your own image
python -m nano_everything.dlm_play --text "Tom found a ___ in the garden."  # masked diffusion LM infilling
python -m nano_everything.jepa_play --start 7,0 --goal 4,2             # plan in a learned latent world model
python -m nano_everything.speech_train say --text "the quick brown fox"  # TTS → .wav, then ASR it back
```

To *implement* a module instead of just running it: open `docs/<track>_tutorial.md`, edit
`nano_everything/<track>_skeleton.py`, and run the tests against your code:

```bash
DLM_IMPL=skeleton python -m pytest tests/test_dlm.py -k forward_process
```

**What you need.** Reading, implementing and grading needs only a CPU. Playing with the
released checkpoints runs on CPU too (seconds per request; the serving-engine kernels and
CUDA-graph sections need a GPU). Training your own models needs one NVIDIA GPU; the times
below are on an H200, a 24 GB consumer card is 2-4x slower. Data is downloaded on first use
(TinyStories 2 GB, COCO 2017 at 64-224 px ~6 GB, LJSpeech 2.6 GB, MNIST 50 MB; BlockWorld
is synthetic). `NANO_DATA` (default `./data`) is the single root for all of it.

## The modules

| # | Module | You build | You play | Oracle |
|---|---|---|---|---|
| 1 | [LLM serving engine](docs/engine_tutorial.md) | paged KV cache, prefix caching, continuous batching, chunked prefill, speculative decoding (n-gram + draft model, rejection sampling), Triton decode + FlashAttention-style prefill kernels, CUDA graphs, FP8 KV, tensor parallel | `engine_play compare`: same text as naive decode, **about 6× faster**, prefix-cache hits on a shared system prompt | bit-exact vs. the uncached loop |
| 2 | [Vision-language model](docs/vlm_tutorial.md) | ViT with 2D RoPE, patch merger, M-RoPE, DeepStack, image tokens inside the LM, two-stage training, catastrophic forgetting and the text-mix fix | caption any image; BLEU-1 **0.62** / BLEU-4 0.21 on COCO val | shape/equivalence tests + held-out BLEU |
| 3 | [Diffusion language model](docs/dlm_tutorial.md) | masked discrete diffusion (LLaDA/MDLM): forward process, ELBO, bidirectional denoiser, confidence/random remasking samplers, infilling | generate, continue, and **fill in the middle** of TinyStories with a step-count dial | analytic ELBO terms |
| 4 | [Text + image → image](docs/imggen_tutorial.md) | flow matching, DiT with adaLN-Zero, in-context image conditioning, classifier-free guidance | colorize, inpaint, and text-to-image at 64×64 on COCO | closed-form flow targets |
| 5 | [Text + image → video](docs/video_tutorial.md) | spatio-temporal patches, 3D RoPE, video DiT, first-frame and prefix conditioning | generate 16-frame clips of digits moving as the text says | deterministic Moving-MNIST simulator |
| 6 | [Speech](docs/speech_tutorial.md) | mel front end, CTC forward algorithm from scratch, Transformer ASR with SpecAugment, beam search; Tacotron-lite TTS with Griffin-Lim | **WER 5.7%** on LJSpeech; say a sentence, transcribe your own voice | CTC vs. `torch.nn.CTCLoss`, WER |
| 7 | [JEPA world model](docs/jepa_tutorial.md) | I-JEPA latent prediction, EMA target encoder, collapse diagnostics, action-conditioned latent dynamics, CEM planning | watch the planner imagine and then execute a path through walls | exact grid dynamics |
| 8 | [Decision models](docs/decision_tutorial.md) | behaviour cloning, Decision Transformer with return conditioning, flow-matching policy, planning in the JEPA model, one table for all | pick any start and goal, compare the four policies frame by frame | BFS shortest path |
| 9 | [Mixture of Experts](docs/moe_tutorial.md) | top-k routing, grouped dispatch, Switch aux loss, z-loss, DeepSeek's aux-loss-free bias balancing, dense→MoE upcycling, expert parallel all-to-all | generate from the MoE and print which experts each token went to | dense baseline at equal FLOPs |
| 10 | [Omni-modal LM: hear and see](docs/omni_tutorial.md) | Whisper-style audio encoder at 25 tokens/s, audio and image tokens behind boundary tokens in one stream, TMRoPE (one clock for audio and video), two-stage recipe that keeps the text model intact | one checkpoint transcribes speech (WER 8.7%), captions photos, and answers "does this spoken caption match this picture?" (80% on real crowd-sourced recordings) | text path bit-exact with the base LM; Module 2 and 6 encoders reused exactly |
| 11 | [Speech in, speech out: neural codec + audio LM](docs/audio_tutorial.md) | SoundStream/EnCodec causal conv codec at 50 Hz, residual VQ with EMA codebooks and dead-code reset, quantizer dropout, multi-scale mel loss, Mimi's semantic codebook distilled from the ASR encoder, MusicGen delay pattern, one Transformer over text + 8 code streams (VALL-E prefix TTS, Moshi inner monologue) | round-trip your own speech at 4 / 2 / 1 / 0.5 kbps and hear what each codebook adds; continue a 2-second speech prompt in speech while the model writes down what it is saying | codec judged by Module 6's recogniser (WER before vs. after); every audio claim comes with a WER |

Recommended order: 1 → 3 → 9 (pure text, builds directly on the base model), then 2 → 4 → 5
(multimodal, each reusing the previous one's ideas), then 6, then 7 → 8. Modules 10 and 11
reuse the Module 2 and Module 6 encoders, so do those first.

## What the models do

Every clip below is a real run of the released checkpoint; nothing is staged.

<table>
<tr><td width="50%" valign="top">

**1 · serving engine: naive loop vs. the engine, same four prompts**

<img src="docs/engine_samples/race.gif" width="100%">

Tokens appear at their measured rates. Same text, about 5× faster; round two hits the prefix cache on the shared system prompt.

</td><td valign="top">

**2 · vision-language model: caption held-out images**

<img src="docs/vlm_samples/captions.gif" width="100%">

Three COCO val images the model never saw, greedy decoding. Hits and misses are both in [vlm_samples.md](docs/vlm_samples.md).

</td></tr>
<tr><td valign="top">

**3 · diffusion LM: text appears by denoising, not left to right**

<img src="docs/dlm_samples/denoise.gif" width="100%">

<img src="docs/dlm_samples/infill.gif" width="100%">

Fill in the middle: the model scores hole lengths 1 to 6 by its own likelihood and keeps the best.

</td><td valign="top">

**4 · text + image → image: watch x_t go from noise to the inpainted bear**

<img src="docs/imggen_samples/bear_denoise.gif" width="100%">

**5 · text + first frame → video**

<img src="docs/video_samples/play_37_labelled.gif" width="70%">

"a 3 moves right slowly and bounces, a 7 moves up quickly and bounces."

</td></tr>
<tr><td valign="top">

**6 · speech: say it, then transcribe it back**

<img src="docs/speech_samples/roundtrip.gif" width="100%">

TTS mel, Griffin-Lim, then the CTC model reads it back. Errors are shown in amber: the round trip is honest, not perfect.

</td><td valign="top">

**7 · JEPA world model: plan in imagination, then act**

<img src="docs/jepa_results/play/plan_70_to_42_labelled.gif" width="60%">

CEM search over the learned latent dynamics; imagined and true states agree on all steps.

</td></tr>
<tr><td valign="top">

**8 · decision models: four policies, one start and goal**

<img src="docs/decision_results/play_all_3-6_to_3-1.gif" width="100%">

Behaviour cloning, Decision Transformer, flow policy, and the CEM planner on the same start and goal, graded against breadth-first search.

</td><td valign="top">

**9 · mixture of experts: which expert gets each token?**

<img src="docs/moe_results/routing.gif" width="100%">

Top-2 of 8 experts per layer, lighting up token by token, with the running load per expert.

</td></tr>
<tr><td valign="top">

**10 · omni-modal LM: a spoken caption and a photo go in, a verdict comes out**

<img src="docs/omni_samples/hear_and_see_surfer.gif" width="100%">

A real Flickr8k speaker reads a caption; the model transcribes it, captions the picture, and says whether they match. Neither modality alone can answer (50%); together 80%.

</td><td valign="top">

**11 · speech in, speech out: a codec you trained, then a Transformer over its tokens**

<img src="docs/audio_samples/say_the_quick_brown_fox_seed0.gif" width="100%">

Eight code streams fill in under MusicGen's delay pattern as the mel grows. Round-tripping real speech through the codec at 4 kbps leaves the recogniser's transcript unchanged (WER 6.9% vs. 5.7% on the original). Speech continuation and text-to-speech from codec tokens are the honest frontier of this module: the handout reports exactly how far a 4-layer model gets on 24 hours of audio.

</td></tr>
</table>

More samples, with the failure cases we found: `docs/<track>_samples.md` and `docs/<track>_results.md`.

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

The base model is a 4-layer, 512-wide, 22.7M-parameter decoder (16 heads, SwiGLU d_ff 1344,
RoPE, 10k BPE) trained on TinyStories; its checkpoint is in the release so Modules 1, 2, 3
and 9 need no pretraining of your own. To reproduce it (about 40 minutes on one H200):

```bash
python -m nano_everything.prepare_tinystories          # download + tokenize, ~5 min on 32 cores
python -m nano_everything.train \
    --train_path data/dlm/tinystories_train_ids.npy --val_path data/dlm/tinystories_valid_ids.npy \
    --vocab_size 10000 --num_heads 16 --d_ff 1344 --max_steps 20000 --batch_size 64 \
    --checkpoint_dir data/base/ckpt && mv data/base/ckpt/step_final.pt data/base/ckpt/tinystories.pt
```

## How grading works

```
docs/<track>_tutorial.md               the handout
nano_everything/<track>_skeleton.py    what you implement; docstrings are the spec
nano_everything/<track>_reference.py   full solution; peek after a section passes
nano_everything/<track>_train.py       training / eval CLI; `play` lives here or in <track>_play.py
tests/test_<track>.py                  the grader, one `-k` filter per section
docs/<track>_samples.md|results.md     what the reference produced
```

Tests select the implementation with `<TRACK>_IMPL=skeleton|reference` (the engine uses
`python test_with_impl.py mine --engine skeleton tests/test_engine.py`). Each handout ends
with a scoring table so you can keep a grade for yourself.

## Why it is small

- **One data root.** `NANO_DATA` (default `./data`) holds every track's data, runs and
  checkpoints; `scripts/download_checkpoints.sh` fills it.
- **One base model.** Nothing modifies `modules.py`. A ViT is the same blocks without the
  causal mask; a DiT is the same blocks with adaLN; an MoE swaps the FFN.
- **One environment for 7 and 8.** `blockworld.py` is a 150-line deterministic grid world,
  so world-model and decision claims are checked against ground truth, not vibes.

## Acknowledgements

The base Transformer in `nano_everything/modules.py` is adapted from
[Stanford CS336 Assignment 1](https://github.com/stanford-cs336/assignment1-basics) (MIT,
Copyright 2025 Stanford University); the handout format is modelled on theirs. The
modules themselves draw on vLLM, SGLang, Qwen-VL, LLaDA/MDLM, DiT and SiT, CogVideoX,
Tacotron, I-JEPA/V-JEPA, Decision Transformer, Diffusion Policy, Switch Transformer,
DeepSeekMoE, Whisper and Qwen2.5-Omni, SoundStream/EnCodec/Mimi, MusicGen and Moshi; each
handout's appendix lists the papers for its track.

## License

MIT. See [LICENSE](LICENSE).
