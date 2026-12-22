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
| 18 | specdec | `# Module 18: Speculative Decoding — Draft Models, Medusa, EAGLE, and DFlash` |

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

## Required structure of a handout (v2, CS336-grade; Module 13 is the model)

The handout is the course text for the module, not a README. Yardstick: the CS336
assignment PDFs (40+ pages, numbered equations, a Problem box with explicit *Deliverables*
for every graded item, written questions beside the coding ones, a reference list).

1. Title, banner, pitch (what you build, why a researcher should care, time estimate).
2. **Contents** (linked list of sections and appendices).
3. **What you will learn**: 3–6 bullets, each a capability the tests or written problems check.
4. **Budget table**: one row per section with points, estimated hours, and compute.
5. "Files" block listing skeleton / reference / train / play / tests / results.
6. "How to work" (tests + `<TRACK>_IMPL=skeleton|reference` + the `-k` convention).
7. Numbered sections §1…§n, each with:
   - **Background**: the mechanism, with its math as LaTeX display equations in
     ```` ```math ```` fences, numbered continuously through the handout by ending the
     display with `\qquad (n)` (`build_pdfs.py` turns the fence back into `$$ … \tag{3} $$`
     for the PDF), notation introduced at first use, citations as `[n]`. GitHub's math
     renderer is the binding constraint. Markdown runs first and strips the backslash of
     `\{ \, \; \! \# \| \_` inside bare `$$ … $$` and `$ … $` (`\,` prints as a comma,
     `\{` vanishes), so display math is always a fence and an inline span containing any
     backslash-escaped punctuation uses the ``$`…`$`` form. Inside math: no `\tag` (Chrome
     collapses the equation into a column), no `\operatorname` / `\phantom` (blocked:
     "macros are not allowed"; use `\mathrm`, `\hspace{1.6em}`), no `\_` inside `\text{}` /
     `\texttt{}` (use `\textunderscore ` or `\mathtt{a\_b}`), a `\\` row break ends its
     line, and `<` is never directly followed by a letter (`x_{< t}`, not `x_{<t}`: the
     HTML sanitizer reads `<t` as a tag). `scripts/check_module.py` fails on every one of these.
   - **A figure** whenever shapes or data flow are involved (PNG under `samples/` or
     `results/`, produced by a script in the module folder, with a caption "Figure k: …").
   - **Spec**: the interface the student implements (class / function signatures with
     parameter meanings and tensor shapes), matching the skeleton docstrings.
   - **Problem box** in CS336 form, every part with a Deliverable:

         > **Problem (name): Title (N points)**
         >
         > (a) Implement `X.forward` and `Y`. **Deliverable:** code in
         > `nano_everything/<track>/skeleton.py` passing `<TRACK>_IMPL=skeleton pytest ... -k "..."`;
         > the test `test_...` is exact (bit-for-bit) / to 1e-5.
         >
         > (b) Written: compute / derive / explain … **Deliverable:** a one-to-two
         > sentence response / a table with one row per … / a derivation of ≤ 10 lines.

     The `-k` terms must select exactly the tests that grade this Problem and no other
     Problem's: pytest matches substrings, so prefer whole test-name fragments
     (`denoise_reveals`, not `denoise`); check with `--collect-only -q`. A box's lines may
     not start with `(i)` / `(ii)` (pandoc turns them into list items). The gate checks both.
   - **Notice**: the researcher's takeaway (unchanged from v1).
8. **Written problems** are required: at least one *accounting* problem per module (parameters,
   FLOPs, cache bytes, latency or throughput at a named real system's shapes) and one *why*
   derivation. Points for written parts count toward the section's total. Answers go in an
   appendix inside `<details><summary>Answer</summary> … </details>` blocks.
9. "Experiments" / "Training" (commands, GPU-hours, what the curve should look like,
   results table from the reference runs, one paragraph of reading per finding).
10. "Try it" (play commands, pasted real output, images/GIFs under `modules/NN_<track>/samples/` or `results/`).
11. Appendices, in this order: A "How this maps to the real system": a table with one row per
    component (data, encoder/tokenizer, architecture pieces, objective, recipe, inference,
    evaluation) classified SAME / SIMPLIFIED (what the real one is) / OMITTED (why), naming the
    production systems (e.g. vLLM, Qwen2.5-VL, LLaDA, SD3, Wan 2.1, Moshi, DeepSeek-V3) and
    where in their code or paper the component lives; B "extensions" / "what is left out";
    C scoring (coding and written points per section); D answers to the written problems;
    then **References**, numbered to match the `[n]` citations (authors, title, venue or
    arXiv id, year, link).
12. A PDF of every handout is built by `python scripts/build_pdfs.py` (pandoc + tectonic; GIFs
    become their first frame) and attached to the checkpoint release; the Markdown stays the
    source of truth.

## Fidelity rule

Every module teaches the mechanism of a real, named system at small scale. The architecture,
objective and inference procedure must be the real ones; only width/depth/data/steps shrink.
Where a stand-in is unavoidable (pixel space instead of a VAE latent, Griffin-Lim instead of a
neural vocoder, a from-scratch encoder instead of a pretrained one), the handout says so at the
point of use AND in Appendix A, and states what the real system does instead. No component
may silently differ from the real design.

## Code

- Reference/skeleton split unchanged; skeletons regenerated by `modules/NN_<track>/make_skeleton.py`
  (or the engine's inline script) after any reference edit. Generators use
  `scripts/skeleton_tools.py` and declare the handout's problems (`Problem(name, section,
  points, k_filter, functions)`), so every stub knows which problem grades it.
- **Every stripped function carries a full docstring in the reference** with this layout:
  one-line summary; the mechanism in words or math; `Args:` (one line per argument with
  its shape, e.g. ``x: ``(B, T, d_model)`` activations``); `Returns:` (shape and meaning);
  `Steps:` (3–8 numbered, one-line, concrete operations in the order the reference does
  them); optional `Pitfalls:` (dtype, masking, off-by-one, convention traps the tests
  catch); the closing `"""` on its own line. The generator moves `Steps:` into the stub's
  `# TODO` block and leaves the rest as the spec, so the skeleton reads

      def forward(self, x, token_positions=None, cache=None):
          """<summary> ... Args ... Returns ... Pitfalls ..."""
          # TODO — Problem (gqa), §1, 3 points. Steps:
          #   1. Default ``token_positions`` to ``arange(T)``.
          #   ...
          # Grader: ATTN_IMPL=skeleton python -m pytest modules/13_attn/test_attn.py -k "gqa or ..."
          raise NotImplementedError

- Kept helpers (constructors, caches, config) have docstrings too; a student should be able
  to implement the module from the skeleton plus the handout without opening the reference.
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
`pytest modules/NN_<track>`. Numbering `NN` follows the modules table (01 engine … 18 specdec).
Showcase and skeleton scripts anchor on `Path(__file__).resolve().parents[2]` (the repo root),
never on the working directory. Re-run the link check after moving anything.
