# nano-everything — handout and code conventions

The project is a STANDALONE repository (working name `nano-everything`). It is not a
CS336 deliverable. The only thing taken from CS336 is the base Transformer in
`modules.py` (adapted from Stanford CS336 Assignment 1, MIT) — credit it exactly once
per handout, at the first mention, and nowhere else.

## Naming

| Module | Track | Handout title (line 1 of `modules/NN_<track>/README.md`) |
|---|---|---|
| 1 | engine   | `# Module 1: Build an LLM Serving Engine` |
| 2 | vlm      | `# Module 2: Teach Your Language Model to See` |
| 3 | dlm      | `# Module 3: Diffusion as a Language Model` |
| 4 | imggen   | `# Module 4: Text + Image → Image with a Flow-Matching DiT` |
| 5 | video    | `# Module 5: Text + Image → Video with a Diffusion Transformer` |
| 6 | speech   | `# Module 6: Speech — ASR with CTC, and TTS as its Mirror` |
| 7 | jepa     | `# Module 7: JEPA World Models` |
| 8 | decision | `# Module 8: Decision Models — Planning, Return Conditioning, Generative Policies` |
| 9 | moe      | `# Module 9: Mixture of Experts` |
| 10 | omni    | `# Module 10: Hear and See — an Omni-Modal LM` |
| 11 | audio   | `# Module 11: Speech In, Speech Out — Neural Codecs and Audio Language Models` |
| 12 | clip    | `# Module 12: Contrastive Vision-Language Pretraining — CLIP and SigLIP` |
| 13 | attn    | `# Module 13: Attention Variants — GQA, MLA, Sliding Window, and State-Space Layers` |
| 14 | arimg   | `# Module 14: Autoregressive Image Generation — a VQ Tokenizer and a Janus-Style Unified Model` |
| 15 | vla     | `# Module 15: Vision-Language-Action — from Pixels and Instructions to Actions` |
| 16 | quant   | `# Module 16: Quantization — Serving the Base Model in 8 and 4 Bits` |
| 17 | rvideo  | `# Module 17: Real Video — Text + Image → Video in the Latent Space of a 3-D Causal VAE` |

Line 3 of every handout is the same italic banner (fill N; no total, the series grows):

    *Part of [nano-everything](../../README.md), module N. Prerequisite: the base
    Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

Then the handout's own one-paragraph pitch.

Wording rules:
- Never write "Assignment 1¾", "CS336 Assignment 1" (except in the banner), "companion to
  Assignment 1", "your Assignment 1 code". Say "the base model", "the base Transformer",
  "`modules.py`", or "Module 1 (the engine)" etc. when cross-referencing another module.
- Cross-reference other tracks as "Module N (`modules/NN_<track>/README.md`)".
- Keep the CS336 *style*: numbered sections, `**Problem (name): …**` boxes with points and
  a `-k` filter line, "Notice" paragraphs aimed at a researcher, a "Try it" section with
  real output pasted in, a scoring appendix.

## Paths (code AND handouts)

- All data/run/checkpoint locations go through `nano_everything/core/paths.py`:
  `data_dir(track)`, `run_dir(track, run)`, `ckpt_path(track, name)`, `TOKENIZER_VOCAB`,
  `TOKENIZER_MERGES`. No literal `/mnt/nvme/...` or other host-specific path or username anywhere in the repo.
- Handouts show relative paths: `data/<track>/...`. The README explains `NANO_DATA` once.
- Released checkpoints live at `data/<track>/ckpt/<name>.pt` and every `play` entry point
  defaults to that path, so after `bash scripts/download_checkpoints.sh` every "Try it"
  command works with no flags.
- Drop `CUDA_VISIBLE_DEVICES=k` and `OMP_NUM_THREADS` from handout commands (the README
  says once: "pick a GPU with CUDA_VISIBLE_DEVICES"). Keep a comment on expected GPU-hours.
- Base-model checkpoints (`checkpoints/tinystories/*.pt`) are referenced as
  `data/base/ckpt/tinystories.pt` via `ckpt_path("base", "tinystories.pt")`.

## Required structure of a handout

1. Title, banner, pitch (what you build, why a researcher should care, time estimate).
2. "What you build" / overview with a figure or table where helpful.
3. "Files" block listing skeleton / reference / train / play / tests / results.
4. "How to work" (tests + `<TRACK>_IMPL=skeleton|reference` + the `-k` convention).
5. Numbered sections §1…§n, each: short theory, Problem box, Notice paragraph.
6. "Training" (commands, GPU-hours, what the curve should look like).
7. "Try it" (play commands, pasted real output, images/GIFs under `modules/NN_<track>/samples/` or `results/`).
8. Appendices, in this order: A "How this maps to the real system": a table with one row per
   component (data, encoder/tokenizer, architecture pieces, objective, recipe, inference,
   evaluation) classified SAME / SIMPLIFIED (what the real one is) / OMITTED (why), naming the
   production systems (e.g. vLLM, Qwen2.5-VL, LLaDA, SD3, Wan 2.1, Moshi, DeepSeek-V3) and
   where in their code or paper the component lives; then optional "extensions" / "what is
   left out"; scoring as the last appendix.

## Fidelity rule

Every module teaches the mechanism of a real, named system at small scale. The architecture,
objective and inference procedure must be the real ones; only width/depth/data/steps shrink.
Where a stand-in is unavoidable (pixel space instead of a VAE latent, Griffin-Lim instead of a
neural vocoder, a from-scratch encoder instead of a pretrained one), the handout says so at the
point of use AND in Appendix A, and states what the real system does instead. No component
may silently differ from the real design.

## Code

- Reference/skeleton split unchanged; skeletons regenerated by `scripts/make_<track>_skeleton.py`
  (or the engine's inline script) after any reference edit.
- `ruff check` clean; tests pass with the reference and fail with the skeleton.
- Every `play` entry point: `python -m nano_everything.<track>_play ...` or a `play` subcommand of
  `<track>_train.py`; must run on CPU for a quick demo when feasible and must print
  something a human can judge.

## Layout (one folder per module, since Dec 21 2026)

```
nano_everything/
  core/            modules.py (CS336 A1), modules_reference.py, paths.py, media_labels.py,
                   blockworld.py, train.py, prepare_tinystories.py
  <track>/         reference.py, skeleton.py, train.py, play.py (one package per module)
modules/
  00_core/         test_kv_cache.py, test_blockworld.py
  NN_<track>/      README.md (the handout), samples.md or results.md, samples/ or results/
                   (GIFs, PNGs, JSON), test_<track>.py, make_skeleton.py, make_showcase.py,
                   experiments.sh when the module has one
docs/              README.md index, STYLE.md, hero.gif, hero.png, share/, showreel.gif
scripts/           repo-level only: export_checkpoints.py, download_checkpoints.sh, make_hero.py
conftest.py        test fixtures (repo root); `pytest modules` runs every grader
```

`<TRACK>_IMPL=reference|skeleton` selects the implementation; commands are
`python -m nano_everything.<track>.train play ...`; one module's tests run as
`pytest modules/NN_<track>`. Numbering `NN` follows the modules table (01 engine … 17 rvideo).
Showcase and skeleton scripts anchor on `Path(__file__).resolve().parents[2]` (the repo root),
never on the working directory. Re-run the link check after moving anything.
