---
name: curate-module
description: Use when writing, upgrading or reviewing a nano-everything module (modules/NN_<track>/README.md handout, nano_everything/<track>/{reference,skeleton}.py, figures, handout.pdf) so it meets the CS336-grade v2 spec, when adding a brand-new module to the series, or when scripts/check_module.py reports failures.
---

# Curate a nano-everything module

## Overview

A module is a self-contained course unit: a handout that reads like a CS336 assignment
(numbered equations, Problem boxes with explicit Deliverables, written accounting and
derivation problems with answers, references, a PDF), a skeleton whose every stub carries
its spec and step plan, a reference that passes the tests, and figures made from shapes,
not from training runs. `modules/13_attn/` is the worked template; `docs/STYLE.md` is the
spec; `python scripts/check_module.py NN_track --tests` is the gate. Work is done when the
gate passes and the handout's math agrees with the reference code's conventions.

**Core principle:** the handout, the stub docstrings and the tests must describe the same
function with the same shapes and the same orientation. When they disagree, the code's
convention wins and the prose is fixed.

## Read first (in this order)

1. `docs/STYLE.md`, sections "Required structure of a handout (v2…)" and "Code".
2. The template: `modules/13_attn/README.md`, `nano_everything/attn/reference.py` (docstrings of
   `GroupedQueryAttention.forward`, `delta_rule_chunked`), `nano_everything/attn/skeleton.py`
   (what a stub looks like), `modules/13_attn/make_skeleton.py`, `modules/13_attn/make_figures.py`.
3. The module you are curating: its README.md, samples.md or results.md, test file,
   reference.py, skeleton.py, make_skeleton.py (if any), make_showcase.py.

## Procedure

Do the steps in this order; each later step depends on the earlier one being final.

1. **Map problems to stubs.** From the current handout's Problem boxes and the test file,
   write the `PROBLEMS = [Problem(name, "§k", points, k_filter, [qualnames])]` list. Every
   function the skeleton strips must belong to exactly one problem. If the module has no
   `make_skeleton.py`, create one from the template; its `KEEP` set is every function whose
   body the current skeleton still has.
2. **Docstrings in reference.py** for every stripped function, in this layout and no other:
   summary line; mechanism in words or math; `Args:` one line per argument with its shape;
   `Returns:`; `Steps:` 3–8 numbered one-line operations in the order the code does them;
   optional `Pitfalls:` naming the test that catches each trap; closing `"""` on its own
   line. Kept helpers (constructors, caches, configs) get a plain docstring if they lack one.
3. **Regenerate the skeleton** with `make_skeleton.py` (it must use
   `scripts/skeleton_tools.py`). Run the tests both ways; fix until reference passes and
   skeleton fails without collection errors.
4. **Figures** in `make_figures.py`: 1–3 matplotlib schematics drawn from shapes, data flow or
   algorithm structure (cache layouts, a masked attention matrix, a tokenizer pipeline, a
   latent-space diagram). Pure matplotlib, CPU, no checkpoints, no training; results plots
   that already exist stay where they are. Save to `samples/` or `results/` and view the PNG
   before using it.
5. **Rewrite README.md** to the handout recipe below. Keep every number that came from a
   real run (results tables, pasted outputs, showcase pass rates) exactly as it was; rewrite
   structure and exposition, not evidence. Convert the key relations into display equations.
6. **Build the PDF**: `PATH=~/.local/bin:$PATH python scripts/build_pdfs.py <track>` writes
   `modules/NN_<track>/handout.pdf`. Render two pages (a Problem page, the Appendix A table)
   with pymupdf and look at them.
7. **Gate**: `python scripts/check_module.py NN_<track> --tests` must exit 0. Then read your
   own written-problem answers once more with a calculator, and fetch every reference's
   arXiv page to confirm it is the paper you meant.
8. **Commit** on the module's branch with a message listing what changed and the gate output.

## The handout recipe (what README.md IS, in order)

1. `# Module N: Title` (exact title from STYLE.md's Naming table).
2. The banner line, then the one-paragraph pitch.
3. `**Contents.**` an inline linked list of every `##` heading.
4. `**What you will learn.**` 3–6 bullets, each a capability a test or written problem checks.
5. `**Budget.**` table: Section | Points (code + written) | Hours | Compute; a Total row.
6. `## 0. Why a researcher should build this` with a table of ideas → where they show up, and
   Figure 1 with an italic `*Figure 1. …*` caption paragraph directly under the image.
7. `## 1. Setup`: files block (skeleton, reference, train/play, experiments, make_*.py,
   test, README, handout.pdf, samples/results), the `<TRACK>_IMPL` lines, **Workflow**,
   **Notation** (every symbol used in the equations), any accounting table used throughout.
8. `## §k Section title` for each section, containing in order: **Background** (prose with
   ```` ```math ```` fenced display equations ending in `\qquad (n)`, numbered continuously (never `$$`: Markdown strips `\{ \, \;` inside it; never `\tag`: GitHub collapses it) through the handout and `[n]`
   citations), a figure where shapes or data flow are involved, **Spec** (signatures,
   parameter meanings, shapes, matching the stub docstrings), the **Problem box**, **Notice**.
9. The Problem box shape:

       > **Problem (name): Title (N + M points)**
       >
       > (a) Implement `A`, `B.forward` (N points). **Deliverable:** code in
       > `nano_everything/<track>/skeleton.py` passing
       > ```bash
       > <TRACK>_IMPL=skeleton python -m pytest modules/NN_<track>/test_<track>.py -k "<filter>"
       > ```
       > `test_x` is exact / to 1e-5; `test_y` checks ….
       >
       > (b) *Written: short title* (M points). The question, with every shape and constant it
       > needs stated in the box. **Deliverable:** a table with one row per … / a one-to-two
       > sentence response / a derivation of at most ten lines.

   Every module has at least one *accounting* written part (parameters, FLOPs, bytes,
   latency or throughput at a named real system's shapes) and one *why* derivation.
10. `## §n Experiments` (or Training): recipe, commands, the results table from the real
    runs, one paragraph of reading per finding, Notice.
11. `## Try it`: commands and pasted real output, the showcase gallery, `*Figure k.*`
    captions for result plots.
12. `## Appendix A: how this maps to the real system` (the SAME / SIMPLIFIED / OMITTED table
    and the where-to-read table), `## Appendix B: extensions`, `## Appendix C: scoring`
    (Section | Code | Written | Total), `## Appendix D: answers to the written problems`
    (one `<details><summary>Problem (name) part (x): title</summary> … </details>` per
    written part, with the arithmetic shown), `## References` (numbered list matching the
    `[n]` citations: authors, title, venue or arXiv id, year, URL).

## Written problems: how to make them real

- Take the shapes from a named production model the module already cites (Appendix A has
  them) and ask for the quantity the module is about: cache bytes, FLOPs per step, parameter
  counts, tokens per second at a bandwidth, codebook bits per second, FID sample budget.
- The derivation part proves the section's defining identity (the thing the exact test
  checks) on paper: absorption, erase-and-insert, the ELBO term, the CTC collapse, the
  flow-matching velocity.
- Write the answer first with real arithmetic, then the question, so every constant the
  solver needs is in the box. Round like an engineer (two significant figures) and say so.

## Conventions that bit the pilot

| Trap | Rule |
|---|---|
| Equation orientation disagrees with code (projector on the wrong side, `S` as `d_v × d_k`) | Derive the equation from the reference's einsum strings; state the convention in Notation |
| Docstring closing `"""` on the last text line | Closing quotes alone on their own line, or `skeleton_tools` raises |
| `make_skeleton.py` / `make_figures.py` using cwd-relative paths | Anchor on `pathlib.Path(__file__).resolve().parents[2]` |
| `![Figure 2](…)` plus an italic caption → PDF shows "Figure 2: Figure 2" | Alt text can stay; `build_pdfs.py` strips it when an italic `*Figure k.` paragraph follows |
| Inline `**Contents.**` list breaks anchors | Anchor = heading lowercased, punctuation removed, spaces → `-`; `§1 Grouped-query attention` → `#1-grouped-query-attention` |
| Inventing numbers for results, speedups or pass rates | Only numbers from results.md / samples.md / pasted outputs; written-problem numbers come from the arithmetic shown in Appendix D |
| Training or running checkpoints to make a figure | Figures are schematics from shapes; existing result plots are reused |
| Host paths (`/mnt/nvme`, `/home/…`) in prose or code | `data/<track>/…` and `$NANO_DATA` only |
| Changing a test to make the skeleton "fail better" | Tests are the grader; they do not change in a curation pass |
| Problem title without points or with points only in the body | `**Problem (name): Title (N + M points)**` on the first line |
| Appendix A verdict "DIVERGENT" or any word other than SAME / SIMPLIFIED / OMITTED | Classify as SIMPLIFIED or OMITTED and state the divergence in words inside the cell |
| Reference list written from memory | For every entry fetch `arxiv.org/abs/<id>` (WebFetch) during curation and fix title / first author / year; entries without an arXiv id point at a real public page |
| Real-system constants (layers, d_model, context, FLOP/s) quoted from memory | Verify against the paper or public config with WebFetch; state every constant inside the Problem box as a given either way |
| A parameter count or other "fact" inherited from the old handout | Recompute from the checkpoint or `train.py` defaults before repeating it (Module 5's "15M" was 25.6M) |
| A wrapped formula whose continuation line starts with `- x` | Markdown reads it as a list item and the math breaks in the PDF; rewrap so no line starts with `- ` unless it is a bullet |
| A bracketed integer list in prose (`[16, 24, 24]`) | Put it in backticks; the gate counts bracketed numbers outside code as `[n]` citations |
| Interface methods that `raise NotImplementedError` in the reference | Leave them; the gate treats them as interfaces, not stubs (or use `abc.abstractmethod`) |
| A blockquote line that starts with `(i)`, `(ii)`, `(iii)` | pandoc makes it a roman-numeral list item and relabels the lettered parts in the PDF; reflow so the line starts with a word (the gate fails on `^> *(i…)`) |
| A `-k` term that is a prefix of another test's name (`denoise` ⊂ `denoiser`, `key_mask` ⊂ `layout_and_key_mask`) | The filter silently grades another Problem's tests; check every filter with `--collect-only -q` and use longer terms; the gate fails on leaks between Problems (a test named by the same term in both filters is a deliberate share and passes) |
| An Appendix A verdict other than SAME / SIMPLIFIED / OMITTED (`DIVERGENT`) | Use SIMPLIFIED or OMITTED and state the divergence in words in the cell; the gate fails on the word DIVERGENT |
| `π0` / `π` in prose | Leave it; `build_pdfs.py` moves prose Greek into math mode because DejaVu Serif's π prints like Cyrillic п |
| A `\|` inside a code span in a table cell | Keep it (GitHub needs it); `build_pdfs.py` drops the escape for pandoc, which splits cells correctly on a bare `|` in backticks |
| A wrapped inline-math line that starts with `- \cos …` | Markdown makes it a list item; reflow so no line starts with `- \cmd` (the gate fails on it outside ```` ```math ```` fences) |
| A null glyph (�) in the PDF: `π0.5`, `\setminus`, `≪`, `≫` | `build_pdfs.py` handles these four; the gate fails on any U+0000 in handout.pdf and names the page — find the symbol there and add a rule to `build_pdfs.py`, not a workaround in the handout |
| A Try-it episode from a sampler (flow, CEM, diffusion) quoted without a device | CPU and CUDA generator streams differ even with the same seed; argmax policies match, samplers do not — name the device, or paste both |
| A bare `$$` block, or `\{ \, \; \! \# \| \_` inside bare `$…$` | GitHub's Markdown strips the backslash before math runs (`\,` renders as a comma, `\{` disappears, `\#` errors); display math is a ```` ```math ```` fence and such an inline span is ``$`…`$`` (verified in headless Chromium; the gate fails on both) |
| `x_{<t}` or any `<` directly followed by a letter inside math | GitHub's HTML sanitizer reads `<t…` as a tag and truncates the equation ("Missing close brace" on a balanced source); write `x_{< t}` (the gate fails on `<letter` in math) |
| `\tag{n}`, `\operatorname{}`, `\text{a\_b}` / `\texttt{a\_b}`, `\phantom`, or a mid-line `\\ ` inside a math fence | GitHub's renderer collapses `\tag` equations into a column, blocks `\operatorname` and `\phantom` ("The following macros are not allowed"; use `\hspace{1.6em}` for alignment padding), errors on `\_` in text macros and eats a mid-line row break; write `\qquad (n)`, `\mathrm{}`, `\textunderscore ` / `\mathtt{}`, and end the line after `\\` (verified in headless Chromium on a GitHub gist; the gate fails on all four) |
| A real-system fact remembered from a paper ("Table 1", "Algorithm 4", "max_ep_len 4096", "ViT ≈ 600M") | Reviewers found one wrong pointer or constant per module; open the paper section / repo file with WebFetch and quote the number it actually gives |

## Parallel curation (several modules at once)

Each worker uses its own worktree so tests import its own tree:

```bash
cd /path/to/nano-everything
git worktree add ../wt/<track> -b handout-v2/<track> main
cd ../wt/<track>
export PYTHONPATH=$PWD NANO_DATA=<shared data root> CUDA_VISIBLE_DEVICES=
```

Workers touch only `modules/NN_<track>/**` and `nano_everything/<track>/**`; shared files
(`docs/STYLE.md`, `scripts/*`, root README) are edited by the integrator after the merge.
The integrator merges each branch into main, runs `python scripts/check_module.py --all`,
rebuilds the PDFs and updates the docs index.

## Adding a brand-new module

Same recipe plus: a `Problem` per section before any code is written; the reference built
test-first against the handout's exact identities; a `train.py` with a `play` subcommand that
runs on CPU from the released checkpoint; a scored showcase (`make_showcase.py` producing
`showcase_gallery.gif` and `showcase.md` with the selection criterion); Appendix A names the
production system and classifies every component. Compute goes through the host rules in the
project memory (free GPUs only, never kill others' processes).
