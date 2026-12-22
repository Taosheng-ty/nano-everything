# Module 15: Vision-Language-Action — from Pixels and Instructions to Actions

*Part of [nano-everything](../../README.md), module 15. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn the vision-language model of Module 2 (`modules/02_vlm/README.md`) into a robot
policy twice over: once the RT-2 /
OpenVLA way [1, 2], where actions are tokens the language model emits after the instruction,
and once the π0 way [4], where a separate "action expert" attends into the VLM and generates
a chunk of actions by flow matching. Both are trained on BFS demonstrations in a rendered
grid world with coloured squares and template instructions, and both are graded closed-loop
in the exact simulator against the BFS optimum, on held-out layouts, on paraphrases never
seen in training, and on two-square scenes where only the language says which square to go
to. Budget: about 600 lines of code, a day for the sections, and about 4 GPU-hours for every
run in the results (the released token model takes 20 minutes on an H200 when it has the GPU
to itself, the released π0 model another 6 minutes on top of it).

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Scenes, instructions and BFS experts](#1-scenes-instructions-and-bfs-experts) ·
[§2 Actions as tokens](#2-actions-as-tokens) ·
[§3 Action chunks](#3-action-chunks) ·
[§4 The flow-matching action expert](#4-the-flow-matching-action-expert) ·
[§5 Experiments](#5-experiments) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- turn a grid-world task into VLA training data: rendered frames, template instructions with
  held-out paraphrases, BFS expert chunks, and a tensor renderer that is pixel-identical to the
  simulator's (every one of these is tested exactly);
- append an action vocabulary to a VLM and train it with the loss on action tokens only, and
  prove your LM loop reproduces Module 2's forward to float precision;
- implement OpenVLA-OFT's parallel decoding next to autoregressive decoding, and account for
  forward passes, FLOPs and latency per action at OpenVLA's and π0's real shapes;
- run a receding-horizon control loop with action chunks and grade it against an exact oracle,
  with a protocol whose boundaries (budget, strictness, wrong goal) are pinned by tests;
- build π0's action expert: a second transformer whose tokens attend to the VLM's per-layer
  keys and values under a block mask, trained by flow matching with the Beta(1.5, 1) time
  distribution and sampled with Euler steps, and derive why one exact step lands on the data;
- read a success-rate table by instruction kind and recognise a capability that arrives as a
  phase transition after a long loss plateau.

**Budget.** Points are coding + written; hours assume you have done Modules 2 and 8.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 Scenes and language | 3 + 2 | 2 | CPU |
| §2 Actions as tokens | 4 + 2 | 3 | CPU |
| §3 Action chunks | 3 + 2 | 1.5 | CPU |
| §4 Action expert | 4 + 4 | 3 | CPU |
| §5 Experiments | 2 + 1 | 1 + waiting | about 4 GPU-hours for every run; 26 minutes for the two released models |
| **Total** | **16 + 11 = 27** | ~11 | |

---

## 0. Why a researcher should build this

A vision-language-action model (VLA) is a VLM with an action head and a robot-data
fine-tuning recipe. The whole field fits in one design axis, how the *action* leaves the
network, and the two answers now in production are the two models you build:

| System | Backbone | How actions come out | Chunk | Trained on |
|---|---|---|---|---|
| RT-2 (2023) [1] | PaLI-X 55B / PaLM-E 12B | 8 integers per step, each one of 256 bins, written as text tokens | 1 | web data co-fine-tuned with the RT-1 robot episodes |
| OpenVLA (2024) [2] | Llama-2 7B + DINOv2 & SigLIP | 7 action tokens per step, overwriting the 256 least-used Llama tokens | 1 | Open X-Embodiment, 970k episodes |
| OpenVLA-OFT (2025) [3] | same | all `K·7` actions in one **parallel** forward pass, continuous, L1 regression head | 8–25 | per-robot fine-tuning |
| Octo (2024) [6] | ViT from scratch | diffusion head over an action chunk, from a readout token | 4 | 800k trajectories |
| π0 (2024) [4], π0.5 (2025) [5] | PaliGemma 3B + a 300M **action expert** | **flow matching** over a 50-step chunk, 10 Euler steps | 50 | 10k hours of teleoperation; π0.5 adds web data and discrete-token pre-training |
| ACT (2023) [7] | ResNet + transformer, CVAE | a chunk of joint targets, temporal ensembling | 100 | 50 demonstrations (about 10 minutes) per task |

Two facts organise this table. First, the VLM is the same object in every row; what the
"robot" part adds is an action representation (discrete tokens or a continuous chunk), a
head that produces it (the LM head itself, or a flow/diffusion expert), and a decoding
regime (one action, a chunk executed open-loop, or a chunk re-planned every step). Second,
the thing the VLM is *for* is language grounding: the instruction must change which part of
the image the policy acts on. That is the property you test here, and the results section
is mostly about how hard it is to get.

| Idea | Where it shows up in your experiments |
|---|---|
| Actions as vocabulary items [1, 2] | the LM head scores five new rows; the loss ignores every image and text position; §2's exact test against Module 2's forward |
| Parallel decoding and chunking [3] | one forward pass per chunk instead of `K`; the released token model; the accounting of §2 (b) and §3 (b) |
| Receding-horizon control [4, 7, 8] | `execute 1` versus `execute K` in §3; the ablation that shows the first action is the only decision that matters on this grid |
| A flow-matching action expert [4, 14] | the block-masked attention of §4; the exact one-step sampler test; the Beta(1.5, 1) time distribution |
| Two-stage recipes [5, 9] | the one-stage flow model never learns colour; the same expert on a finished token backbone learns it in a thousand steps |
| Delayed generalisation [10, 11] | colour sits at chance for 12–16k steps and then switches on over 2–4k; the loss plateau at 0.03 is not convergence |

For someone doing RL on LLM agents, the mapping is direct. An agent's tool call is an
action token sequence emitted after an observation and an instruction; the VLA is that
object with pixels for the observation. The choice between "actions as tokens" and "a
separate action head trained by a different loss" is the same choice as between
text-formatted tool calls and a structured decoding head. And §5's finding, that a policy
can be perfect on every instruction that reduces to a *position* while being at chance on
the one that requires *binding a word to a visual attribute*, is the embodied version of a
benchmark that looks solved until you change the surface form.

![Figure 1](results/fig_vla_sequence.png)

*Figure 1. One decision, at this module's shapes. Top: the 112×112 frame is 8×8 patches of
14 pixels (one grid cell each), the ViT and the 2×2 merger make 16 image tokens, and the LM
sequence is the image block, the instruction, the `<|action|>` boundary and `K = 4` action
slots; the labels row shows that the loss covers the action slots only and that each slot is
predicted from the position before it. Bottom: the two heads. (a) The token head reads the LM
head at the action positions, autoregressively or in one parallel pass. (b) The flow head is a
4-layer expert of width 256 whose `K` noisy action tokens attend to the LM's per-layer keys and
values and predict a velocity, integrated with 10 Euler steps.*

**The deliverable is a table**, success rates per scene type for both heads and three
baselines, and a figure of how one capability appears during training. The environment is
`nano_everything/core/blockworld.py` (Module 7, `modules/07_jepa/README.md`, and Module 8,
`modules/08_decision/README.md`), rendered here at 112×112 with one 14-pixel
cell per ViT patch, with one or two coloured squares drawn on it.

**Not built here.** Real robots, continuous joint spaces, proprioception, multi-camera input,
teleoperation data, web-data co-training. Appendix A says what each real system does instead
and Appendix B where it would plug in.

**Recommended path.** §1 → §2 → §3 → §4, then §5. §2 and §4 carry the most points; §3 is
short but its protocol tests are exacting.

---

## 1. Setup

```
nano_everything/core/blockworld.py      ← the shared environment (read it; do not edit it)
nano_everything/vlm/reference.py        ← Module 2's VLM (ViT, merger, M-RoPE); imported, not edited
nano_everything/vla/skeleton.py         ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/vla/reference.py        ← full solution; peek only after a section passes
nano_everything/vla/train.py            ← prepare / train / eval / curve / play CLI (§5, Try it)
modules/15_vla/make_skeleton.py         ← regenerates the skeleton from the reference
modules/15_vla/make_figures.py          ← Figures 1–3 of this handout
modules/15_vla/make_showcase.py         ← scored gallery of held-out episodes (results/showcase.md)
modules/15_vla/test_vla.py              ← the grader, one group per section
modules/15_vla/README.md                ← this handout (handout.pdf is the same text typeset)
modules/15_vla/results.md               ← numbers and figures from the reference runs
modules/15_vla/results/                 ← figures, showcase GIFs, eval JSON, showcase.md
data/vla/ckpt/{openvla,pi0,vision_only}.pt   ← released checkpoints (bash scripts/download_checkpoints.sh vla)
```

Select the implementation with an environment variable:

```bash
VLA_IMPL=skeleton  python -m pytest modules/15_vla/test_vla.py -k "regions or render_scene"   # your code, one section
VLA_IMPL=reference python -m pytest modules/15_vla/test_vla.py                                 # sanity check the grader
```

Every test runs on CPU in a few seconds with a 2-layer `d = 64` LM and a 2-layer `d = 32` ViT,
except the GPU-marked one, which trains a small model for a minute and is skipped without
CUDA. The reference runs need Module 2's released checkpoint (`data/vlm/ckpt/final.pt`) and the
base LM (`data/base/ckpt/tinystories.pt`); `play` and `eval` only need the released VLA
checkpoints. `NANO_DATA` sets the data root for everything (`data/` below the repo by default);
pick a GPU with `CUDA_VISIBLE_DEVICES`.

**Workflow.** Read the section, open the functions it names in `vla/skeleton.py`. Each stub has
a docstring that is the spec (arguments with shapes, return value, pitfalls the tests catch)
and a `# TODO` block listing the steps the reference takes and the grader command. Implement,
run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's takeaway.
Written parts of a problem go in a notebook or text file of your own; the answers are in
Appendix D, so check yourself only after writing.

**Notation.** $B$ batch, $T$ tokens in the LM sequence, $L$ instruction tokens, $n$ image
tokens per frame, $K$ actions per chunk, $A = 5$ discrete actions (`stay, up, down, left,
right`), $d$ the LM width (512), $H = 16$ heads of $d_h = 32$. $`x_0 \in \{-1, +1\}^{K \times A}`$
is a chunk as centred one-hots, $\varepsilon \sim \mathcal N(0, I)$ noise, and the flow time
$t$ runs from $t = 1$ (pure noise) to $t = 0$ (data), **the convention of the openpi code and of
`vla/reference.py`**; the π0 paper writes the same path with $\tau = 1 - t$, so its "low $\tau$"
is our "high $t$". $d_{\text{BFS}}$ is the shortest-path length of a scene.

**The environment, in one paragraph.** `BlockWorld` is the 8×8 grid with fixed walls from
Module 8, with its `transition` and `shortest_path` (BFS) as the dynamics and the oracle. This
module does not use its renderer: §1 draws the grid at 14 pixels per cell (112×112, so one
cell is one ViT patch and the 2×2 merger makes 16 image tokens per frame), with one or two
coloured squares on free cells and the red agent drawn as a smaller square so that a square
it stands on stays visible as a frame. Actions are Module 8's `stay, up, down, left, right`.

**Shapes used throughout.** Everything below is at the released models' shapes; the tests use
smaller ones.

| quantity | value | where it comes from |
|---|---|---|
| frame | 3 × 112 × 112 uint8 | 8 cells × 14 px |
| patches per frame | 64 | $(112 / 14)^2$ |
| image tokens per frame, $n$ | 16 | 2×2 merge, eq. 1 |
| instruction tokens, $L$ | 5–15 | the 10k BPE tokenizer; "go to the green square" is 5 |
| LM sequence, $T$ | $2 + 16 + L + 1 + K$ | one frame, eq. 3: the vision start and end tokens around the 16 pads, the text, the action boundary token, $K$ slots |
| vocabulary | 10,009 | 10,000 + 3 vision tokens + `<|action|>` + 5 actions |
| ViT + merger / LM / expert parameters | 14.0 M / 22.7 M / 4.4 M | counted from `build_vla` |

---

## §1 Scenes, instructions and BFS experts

**Background.** Robot VLA data is teleoperation: a human drives the arm while a language
annotation ("put the cup in the sink") is attached to the episode [1, 2, 4]. The two things that
make such a dataset informative are that the instruction *selects* among possible behaviours
in the same scene, and that the test set differs from the training set in ways the policy
must generalise over. We build both properties in. A scene has a start cell, one or two
squares with distinct colours (green, blue, yellow, purple, orange), and an instruction that
names the target one of three ways: by colour ("go to the green square"), by coordinates
("move to row 3, column 1", 0-based like the maps the play script prints), or by quadrant
("reach the square in the top left corner"). Each kind has several training templates and a
disjoint set of **held-out templates** that are never used for training. Scenes with one
square are "plain": any policy that walks to the only square is right. Scenes with two squares
are "ambiguous": the image alone is at chance, and the instruction decides. A fixed set of 150
`(start, target)` cell pairs is **held out** from training entirely, so every evaluation scene
is a layout the policy has not seen.

The frame is sized so that the vision side of Module 2 needs no change: with patch size $p$ and
merge factor $m$, a frame of side $S$ gives

```math
n = \left(\frac{S}{p\, m}\right)^2 = \left(\frac{112}{14 \cdot 2}\right)^2 = 16
\qquad (1)
```

image tokens, one per 2×2 block of grid cells. OpenVLA feeds one 224×224 image at patch 14
with no merge, $n = 256$; π0 feeds two or three such images.

The expert is BFS (`BlockWorld.shortest_path`, deterministic tie-break), and a training row is
one expert step: the frame at step $t$, the instruction, and the next $K$ expert actions,
padded with `stay` past the goal (the expert parks, as ACT's "hold" does [7]):

```math
y_t = \big(a_t, a_{t+1}, \dots, a_{t+K-1}\big), \qquad a_j = \texttt{stay} \;\; \text{for } j \ge d_{\text{BFS}},
\qquad t = 0, \dots, d_{\text{BFS}} .
\qquad (2)
```

Frames are not stored: a training set of 400k episodes is 240 MB of cell positions, colour
indices and token ids, and the batch is rendered on the GPU by a tensor renderer that is
pixel-identical to the numpy one the simulator uses.

**Spec.** `resolve_instruction(text, objects)` is the inverse of the given `fill_template`
(a colour word, "row R … column C", or a quadrant phrase → the index of the square meant,
`None` if nothing matches exactly one square); `render_scene(env, pos, objects) → (3, 112,
112) uint8`; `render_batch(walls, pos, obj_cells, obj_colours)` with slot colour `−1` = empty,
which must equal `render_scene` pixel for pixel; `chunk_targets(actions, t, K)` is eq. 2.
Provided, read them: `region_of` and `fill_template`, `sample_scene` (rejection sampling with
the held-out filter; quadrant instructions require the squares to sit in different quadrants),
`heldout_pairs`, `make_scene_set`, `expert_episode`, `build_dataset`, `frames_to_patches`
(Module 2's CLIP normalisation and `patchify_batch`), `TRAIN_TEMPLATES` / `HELDOUT_TEMPLATES`.

> **Problem (scenes_and_language): Scenes, instructions and expert data (3 + 2 points)**
>
> (a) Implement `resolve_instruction`, `render_scene`, `render_batch` and `chunk_targets`
> (3 points). **Deliverable:** code in `nano_everything/vla/skeleton.py` passing
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "regions or render_scene or sampling or expert_episode"
> ```
> `test_regions_and_templates_round_trip` fills every training and held-out template for both
> squares of a two-square scene and requires `resolve_instruction` to recover the target, and
> `None` for an instruction that fits both squares or neither.
> `test_render_scene_matches_tensor_renderer_and_is_invertible` is exact: the tensor renderer
> must match the numpy one pixel for pixel (including an empty `−1` slot), the agent must be
> recoverable from the pixels, and a square under the agent must remain visible.
> `test_expert_episode_and_chunks` pins eq. 2, including the all-`stay` row on the goal.
>
> (b) *Written: observation tokens and the data budget* (2 points). (i) Using eq. 1, give the
> image tokens per observation for this module (112×112, patch 14, 2×2 merge), for OpenVLA
> (one 224×224 image, patch 14, no merge) and for π0 (three 224×224 images, patch 14, no
> merge), and the ratios to this module. (ii) `prepare` produced 400,000 scenes and 2,769,058
> rows. Give the mean rows per scene and the mean BFS length, the number of rows drawn in
> 20,000 steps of batch 256 (with replacement), the mean number of times a row is drawn, and
> the fraction of rows never drawn, using $(1 - 1/N)^n \approx e^{-n/N}$. **Deliverable:** the
> three token counts with their ratios and the five data-budget numbers, each with its
> arithmetic, to two significant figures.

**Notice.** The three instruction kinds are not equally hard, and the difference is the
subject of §5. "Row 3 column 1" and "top left" are *positions*: the model has to find a square
near a position the text names. "Green" is an *attribute*: the model has to find the square
whose visual content matches a word, wherever it is. In the LM both are attention from a text
token (or the action slot) to image tokens; position-conditioned attention is what rotary
position embeddings make cheap (a query rotated by a position prefers keys at that relative
offset, and M-RoPE [12] gives image tokens their grid coordinates), attribute-conditioned
attention needs a learned alignment between a word embedding and a visual feature. Keep that
distinction in mind when you design evaluation sets for your own agents: a benchmark whose
instructions all reduce to positions, ids, or names the model can copy will not tell you
whether it grounds anything.

---

## §2 Actions as tokens

**Background.** RT-2's insight [1] was that a VLM already knows how to emit tokens after an
image and a prompt, so the only thing a robot policy needs is a vocabulary for actions. RT-2
discretises each of 8 action dimensions into 256 bins and writes the bin numbers as text; the
PaLI-X variant uses the number tokens the tokenizer already has, the PaLM-E variant
*overwrites* the 256 least frequent tokens. OpenVLA [2] does the same with Llama-2 (7 action
tokens per step, the 256 least-used tokens overwritten) and trains with the ordinary
next-token loss restricted to the action tokens. Everything else is the VLM: the images
become tokens through the vision encoder and projector, the instruction is text, and the
action tokens follow.

Ours appends tokens instead of overwriting them. `VLAConfig` extends Module 2's `VLMConfig`
with `<|action|>` (the boundary after the instruction) and one token per discrete action, all
after the three vision tokens, so the embedding table and the LM head grow by six rows (10,000
+ 3 + 6 = 10,009). With a 10k tokenizer we own there is nothing to overwrite; the mechanism,
*an action is a vocabulary item the LM head scores*, is RT-2's. The sequence is

```math
\underbrace{\texttt{<|vision\textunderscore start|>}\; \texttt{<|image\textunderscore pad|>}^{\times n}\; \texttt{<|vision\textunderscore end|>}}_{\text{one block per frame}}
\;\; w_1 \dots w_L \;\; \texttt{<|action|>} \;\; a_1 \dots a_K ,
\qquad (3)
```

of length $T = (n + 2)\cdot\text{history} + L + 1 + K$, right-padded with `eos` to the longest
row of the batch, and the loss is the next-token
cross-entropy on the $K$ action slots only,

```math
\mathcal L_{\text{tok}} = -\frac{1}{B K} \sum_{b} \sum_{j=1}^{K} \log p_\theta\!\left(a_j^{(b)} \,\middle|\, \text{image}, w_{1:L}, \texttt{<|action|>}, a_{< j}\right),
\qquad (4)
```

where the logit for $a_1$ is read at the `<|action|>` position and the logit for $a_{j+1}$ at the
position of $a_j$ (Figure 1, labels row). The backbone is Module 2's VLM, but this class runs
the LM loop itself (as the VLM does with the base LM) because it needs two things the VLM's
`forward` does not expose: several frames per sequence (§3) and the per-layer keys and values
of the prefix (§4). With one frame its logits equal `VLM.forward` to float precision, and a
test checks exactly that.

**Spec.** `VLAConfig.action_start_id / first_action_id / action_id(a) / vocab_size` are
given. `build_batch(instr, actions, cfg, n_img, history, chunk, decode, use_text,
action_start)` builds the whole batch at once from instruction ids padded with `−1`: the image
block(s), the text, `<|action|>`, then either the teacher-forced action tokens (`decode="ar"`)
or `<|action|>` placeholders (`decode="parallel"`, §3), right-padded with `eos`; `labels` is
`IGNORE_INDEX` everywhere except the $K$ action slots; `prefix_len[b]` is the index of row
`b`'s first action slot. `VLA.backbone(ids, frames)` → `(ln_final(x), [(k, v)] per layer,
position ids)`: embed, scatter the merged image tokens into the pad slots, M-RoPE from one
template row, the per-layer loop keeping the rotated keys and values. `VLA.token_loss` is
`VLM.loss` on `build_batch`'s labels (eq. 4). `VLA.decode_actions` is greedy: $K$ forward
passes, each taking the argmax over the **action tokens only** (RT-2 restricts the output
vocabulary to the action tokens whenever it is prompted for an action [1]; OpenVLA reports no
constraint; our model never emits anything else, and constraining removes a failure mode that
is not what you are measuring), or one pass in parallel mode.

> **Problem (action_tokens): Actions as tokens (4 + 2 points)**
>
> (a) Implement `build_batch`, `VLA.backbone`, `VLA.token_loss` and `VLA.decode_actions`
> (4 points). **Deliverable:** code in `nano_everything/vla/skeleton.py` passing
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "config or build_batch or token_loss or backbone or decode_actions"
> ```
> `test_build_batch_layout_ar_parallel_and_vision_only` pins every token id of eq. 3 for two
> rows of different instruction lengths, both decoding modes, two frames, and the vision-only
> baseline (no text). `test_backbone_matches_module2_vlm_forward_exactly` is the key test: with
> one frame, your loop and Module 2's `VLM.forward` must agree to 1e-5.
> `test_token_loss_counts_only_action_tokens` recomputes eq. 4 by hand from the logits.
> `test_decode_actions_is_greedy_and_constrained` feeds the decoded chunk back in and requires
> each slot's constrained argmax to reproduce it, in both modes.
>
> (b) *Written: control-loop accounting at OpenVLA shapes* (2 points). Take OpenVLA as a
> dense model of $N = 7 \times 10^9$ parameters in bf16 (2 bytes per weight) on an A100
> (take 312 TFLOP/s bf16 and 2.0 TB/s of memory bandwidth as given), with one 224×224 image
> (256 image tokens), a 32-token prompt, and 7 action tokens per time step. Count a forward
> pass over $T$ tokens as $2 N T$ FLOPs, and assume a KV cache so that each later
> autoregressive step processes one token but must read every weight once. Give, for (i)
> autoregressive decoding of one action (one prefill pass + six single-token passes), (ii)
> OpenVLA-OFT parallel decoding of one action (one pass over the prefix + 7 placeholder tokens)
> and (iii) parallel decoding of a chunk of $K = 8$ actions (one pass over the prefix + 56
> placeholders): the number of forward passes, the FLOPs, the lower bound on latency
> (compute time or weight-read time, whichever is larger, summed over passes) and the implied
> ceiling on actions per second. Then compare with the measured A100 throughputs in the
> OpenVLA-OFT paper [3], Table II: 4.2 Hz, 15.9 Hz and 108.8 Hz for the three regimes.
> **Deliverable:** a three-row table (passes, FLOPs, latency bound, actions/s bound) and one
> to two sentences on how the measured ratios compare with the bounds.

**Notice.** `test_token_loss_counts_only_action_tokens` is the OpenVLA loss: the image prefix
and the instruction are never predicted. That is also why the LM's language ability is not
protected by anything here. Module 2 showed that caption-only fine-tuning destroys the text
prior in a few thousand steps and that mixing text back in repairs it; RT-2's "co-fine-tuning"
with web data and π0.5's co-training on VQA [5] exist for the same reason, and §5 shows a case
where the missing web data costs something more specific than fluency. Then look at the
accounting of (b): a decode step of a 7B model reads 14 GB of weights for 14 GFLOP of work, so
autoregressive action tokens are bandwidth-bound and sequential, which is the whole case for
parallel decoding and for chunking; the prefix pass, by contrast, is compute-bound at a few
hundred tokens, so the image tokens are where the FLOPs go.

---

## §3 Action chunks

**Background.** A chunk of $K$ future actions per decision (ACT [7], Diffusion Policy [8],
OpenVLA-OFT [3], π0 [4]) does two things: it lets the policy commit (fewer re-decisions,
smoother behaviour), and it amortises inference (one forward for $K$ steps). It costs
reactivity: an error inside a chunk is not corrected until the chunk ends. Module 8 measured
this as the open-loop versus closed-loop gap of chunked BC; here the same knob is `execute`:
decode $K$, execute 1 and re-observe (receding horizon), or execute all $K$ (open loop). π0
decodes 50 actions and executes 25 (0.5 s at 50 Hz) before re-planning (Appendix D of [4]);
OFT executes its whole chunk of 8 (LIBERO) or 25 (ALOHA) before querying the model again.
Neither uses `execute 1`; it is the default here because the grid makes a decode cheap. A second knob is how the chunk is *decoded*. Autoregressive decoding
(RT-2, OpenVLA) spends one forward pass per action token. OpenVLA-OFT's parallel decoding
feeds $K$ empty action embeddings and reads all $K$ predictions from one pass; we implement
it as `<|action|>` placeholders at the action slots, keeping the LM's causal mask (OFT also
lifts the mask among the action slots and regresses continuous actions with an L1 head;
Appendix A). The code also takes `history=2` (the previous frame as a second image block,
numbered by M-RoPE as a second image), which is how π0 feeds several cameras; the grid state
is fully observed in one frame, so the released models use one, as OpenVLA does.

![Figure 2](results/fig_chunk_timeline.png)

*Figure 2. The seven chunks the released token model decoded on the "Try it" episode (BFS 7,
$K = 4$), under the two execution knobs. With `execute 1` every chunk is a full four-step plan
and only its first action runs: seven decodes, and each plan is the previous one shifted by
one. With `execute 4` the first chunk runs to its end before the policy looks again: two
decodes. The decode count per episode is $\lceil \text{steps} / e \rceil$, the forward passes
per decode are $K$ (autoregressive) or 1 (parallel).*

The evaluation protocol is exact because the oracle is. An episode gets a budget of

```math
\text{budget} = \max\!\big(4,\; \lceil 2\, d_{\text{BFS}} \rceil\big), \qquad
\text{success} \iff \text{on the instructed square within the budget}, \qquad
\text{strict} \iff \text{success and steps} \le d_{\text{BFS}} + 2 ,
\qquad (5)
```

and an episode that ends on the *other* square is a `wrong_goal`.

**Spec.** `VLAPolicy.act(frames, idx)`: for the scenes in `idx` whose queue is empty, stack their
last `history` frames (the first step repeats the current one), decode or sample one chunk
per scene, keep the first `execute` actions as the queue, log the full chunk in `chunk_log`;
then pop one action per scene. `run_episodes(policy, env, scenes)` plays every scene in
lockstep with the budget of eq. 5, stops a scene when the agent stands on the instructed
square or the budget is spent, and records `opt, steps, budget, success, strict, wrong_goal,
positions, actions, chunks`. `summarize` reduces a list of those to rates and the mean
`steps / BFS` over successes.

> **Problem (chunking_protocol): Chunked execution and the evaluation protocol (3 + 2 points)**
>
> (a) Implement `VLAPolicy.act`, `run_episodes` and `summarize` (3 points). **Deliverable:**
> code in `nano_everything/vla/skeleton.py` passing
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "policy or protocol"
> ```
> `test_vla_policy_executes_chunks_then_replans` uses a stand-in model that always returns the
> same chunk and counts the decode calls: `execute=2` must give the pattern 1 2 1 2 1 from
> three calls, and a scene whose queue is non-empty must not be re-decoded while another one
> is. `test_run_episodes_protocol` places an arrival on step `budget` and on `budget + 1`,
> checks the `BFS + 2` strictness boundary, and checks that walking to the other square is
> recorded as a wrong goal unless the instructed square lies on the way.
>
> (b) *Written: decodes and wall-clock on the "Try it" episode* (1 point). The pasted output
> below shows the released token model (parallel decoding, `execute 1`) solving a BFS-7 scene
> with seven decodes in 0.3 s of CPU inference, and the π0 model the same scene in 0.5 s.
> Take one backbone forward pass to cost the same in both decoding modes. Give the number of
> forward passes and the inference time per episode for the four combinations of decoding
> (autoregressive / parallel) and execution (`execute 1` / `execute 4`, decodes
> $= \lceil 7 / e \rceil$), and the cost of one π0 chunk (one backbone pass + 10 expert steps).
> **Deliverable:** a 2×2 table of (passes, seconds) and the π0 number.
>
> (c) *Written: why re-planning bounds the damage of one wrong decision* (1 point). On a grid
> where every move is reversible, suppose the policy makes exactly one wrong decision, i.e. one
> decoded chunk whose first $e$ actions lead away from every shortest path, and every other
> decision is optimal. Show that the episode takes at most $2e$ steps more than $d_{\text{BFS}}$,
> so that the strict criterion of eq. 5 tolerates one wrong decision only when $e = 1$, and
> that the budget of eq. 5 tolerates at most $\lfloor d_{\text{BFS}} / 2e \rfloor$ wrong decisions.
> Give the two counts for $d_{\text{BFS}} = 7$ with $e = 1$ and $e = 4$. Relate the result in one
> sentence to the compounding-error argument for behaviour cloning [15]. **Deliverable:** a
> derivation of at most ten lines plus the sentence.

**Notice.** Two results in `modules/15_vla/results.md` belong to this section. Parallel decoding is
the released token model: it decodes a chunk in one forward pass instead of four and is at
1.00 / 0.99 on the two-square sets; the autoregressive run of the same recipe is at 0.98 / 0.91,
and §5 explains why that gap is about *when* one capability arrived in each run rather than
about decoding (on every position-shaped instruction both are at 1.00). This is OFT's headline
on a grid where the four actions of a chunk are nearly determined by the state: the gain is
latency, not accuracy, here as there. Open-loop execution of the whole chunk (`execute 4`)
costs nothing on plain scenes and within noise on ambiguous ones, because the only decision
that matters is the first and it is re-made every fourth step; part (c) says why that is safe
when the first decision is almost always right and dangerous when it is not. The knob that
*does* matter for a VLA at scale is reactivity versus latency, and the fair way to measure it
is wall-clock per environment step at a fixed success rate, which the `eval` command prints.

---

## §4 The flow-matching action expert

**Background.** π0 [4] keeps the VLM (PaliGemma [13]) and adds a second, smaller transformer,
the *action expert*, with its own weights, whose tokens are the $K$ noisy actions of a chunk.
The two are one network in the attention sense: at every layer, action-expert queries attend
to the concatenation of the VLM's keys and values for the prefix (image and language tokens)
and the expert's own keys and values for the action tokens, with a block mask so that the
prefix never attends to actions (Figure 3). The expert's output is the velocity of a
flow-matching model [14] over the chunk. With the chunk as centred one-hots
$`x_0 \in \{-1, +1\}^{K \times A}`$ and $\varepsilon \sim \mathcal N(0, I)$,

```math
x_t = t\,\varepsilon + (1 - t)\, x_0, \qquad
\mathcal L_{\text{flow}} = \mathbb E_{x_0, \varepsilon, t}\, \big\| v_\theta(x_t, t \mid \text{image}, w_{1:L}) - (\varepsilon - x_0) \big\|^2 ,
\qquad (6)
```

so the target velocity is the constant $\varepsilon - x_0$ along the straight path from data
($t = 0$) to noise ($t = 1$). The flow time is not uniform: π0 draws

```math
t = 0.999\, u^{2/3} + 0.001, \quad u \sim \mathcal U(0, 1), \qquad \text{i.e. } t \sim \text{Beta}(1.5, 1)
\text{ with density } p(t) = 1.5\sqrt{t} \text{ and mean } 0.6 ,
\qquad (7)
```

more mass at the noise end, where the velocity is hardest to learn. Module 8 built the same
objective with a small MLP conditioned by concatenation (`modules/08_decision/README.md` §5)
and with uniform time; this section is the π0 architecture around it. One expert layer, for
the $K$ action tokens $x \in \mathbb R^{K \times d_e}$ and this LM layer's rotated prefix keys and
values $K_{\text{pre}}, V_{\text{pre}} \in \mathbb R^{T \times d_h}$ per head, is

```math
o = \mathrm{softmax}\!\left(\frac{q\, [K_{\text{pre}};\, k]^{\!\top}}{\sqrt{d_h}} + M\right) [V_{\text{pre}};\, v],
\qquad M_{\cdot, j} = \begin{cases} 0 & j \text{ is a real prefix token or an action token} \\
-\infty & j \text{ is padding,} \end{cases}
\qquad (8)
```

with $q, k, v$ the expert's own projections of $\mathrm{RMSNorm}(x)$ into the LM's
$H \times d_h$ attention width, RoPE on $q$ and $k$ at positions that *continue* the text
counter, no causal mask among the $K$ action tokens, a residual, and a SwiGLU residual.
Sampling integrates the learned velocity backwards in time with $S$ Euler steps,

```math
x^{(0)} \sim \mathcal N(0, I), \qquad x^{(i+1)} = x^{(i)} - \frac{1}{S}\, v_\theta\!\left(x^{(i)}, t_i\right), \quad t_i = 1 - \frac{i}{S}, \qquad S = 10 ,
\qquad (9)
```

and the chunk is the argmax of $x^{(S)}$ along the action axis at execution. One detail: the
prefix the expert attends to ends with the `<|action|>` token, where π0's ends with the
robot's state token, so that the expert's positions continue from a boundary rather than from
the last text token; the Notice below reports that it does not matter.

![Figure 3](results/fig_expert_mask.png)

*Figure 3. The attention of the two-expert network, rows are queries and columns are keys,
for a short row of a batch (a 2×2 merged image, three instruction tokens, `<|action|>`, two
padding tokens, four action tokens). The prefix is the LM's causal attention, computed once;
its keys and values are kept per layer. The expert's action tokens attend to every real
prefix token (the key mask removes the padding) and to each other with no causal mask. The
grey block is never computed: the prefix does not see the actions, which is what lets the same
prefix encoding serve all ten Euler steps.*

**Spec.** `sample_flow_time(n, generator)` is eq. 7 by inverse CDF (one `torch.rand` draw).
`ExpertBlock.forward(x, cos, sin, k_pre, v_pre, key_mask)` is eq. 8: pre-norm; q/k/v from the
expert width $d_e = 256$ to the LM's attention width so heads line up; rotate q and k with the
*continued* text positions; keys and values are `cat(prefix, own)` with the key-padding mask
for the prefix and all-ones for the $K$ action tokens; `output_proj` back to $d_e$; residual;
SwiGLU residual. `ActionExpert.forward(x_t, t, kvs, key_mask, cos, sin, readout)`: tokens are
`action_in(x_t)` concatenated with π0's sinusoidal time embedding, through `Linear → SiLU →
Linear`, plus `readout_in(readout)` broadcast over the $K$ tokens when a readout is given; one
block per LM layer, each reading that layer's `(k, v)`; `action_out(ln_final(h))`.
`VLA.prefix_context(frames, instr)` runs the backbone over image + instruction (+ `<|action|>`
when `readout=True`), returns the per-layer `(k, v)`, the key mask (`arange(T) < prefix_len`),
`cos, sin` for $K$ positions continuing each row's text counter, and the final hidden state at
the last prefix position (or `None`). `VLA.flow_loss` is eq. 6: draw $\varepsilon$, then $t$;
MSE against $\varepsilon - x_0$. `VLA.sample_actions` is eq. 9 with the prefix encoded once.

> **Problem (action_expert): π0's action expert (4 + 4 points)**
>
> (a) Implement `sample_flow_time`, `ExpertBlock.forward`, `ActionExpert.forward`,
> `VLA.prefix_context`, `VLA.flow_loss` and `VLA.sample_actions` (4 points). **Deliverable:**
> code in `nano_everything/vla/skeleton.py` passing
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "flow or expert_block or sample_actions or save_and_load"
> ```
> `test_flow_time_is_pi0_beta_and_replayable` checks the Beta mean (0.6, not 0.5) and replays
> the single `rand` draw. `test_expert_block_attends_to_prefix_and_respects_key_mask` changes a
> *masked* prefix key/value and requires the output not to move, changes a visible one and
> requires it to move, and checks that action tokens see each other.
> `test_flow_loss_is_zero_for_the_true_velocity` replays $\varepsilon$ and $t$ from the seed and
> hands an oracle velocity $\varepsilon - x_0$, for which the loss must be below 1e-10 (and above
> 1 for the flipped sign). `test_sample_actions_direction_and_start` requires one Euler step
> with the straight-path velocity to land exactly on $x_0$ from any noise.
>
> (b) *Written: the flow-matching chunk objective* (2 points). From eq. 6, (i) show that the
> time derivative of $x_t$ along the path is $\varepsilon - x_0$, (ii) state the minimiser of the
> squared loss over all functions $v(x, t)$ as a conditional expectation and say in one sentence
> what it means for a scene with two equally likely expert chunks, (iii) show that one Euler
> step of eq. 9 from $t = 1$ with the exact conditional velocity $v = x_1 - x_0$ lands exactly on
> $x_0$, and (iv) derive from the Beta(1.5, 1) density its CDF, the inverse-CDF sampler of eq.
> 7, its mean, and the probability that $t > 0.5$. **Deliverable:** a derivation of at most ten
> lines and the two numbers.
>
> (c) *Written: control-loop accounting at π0 shapes* (2 points). Take π0's VLM as
> $N_{\text{vlm}} = 3 \times 10^9$ parameters and its action expert as $N_{\text{exp}} = 3 \times 10^8$,
> both bf16, a prefix of 800 tokens (three 224×224 images at 256 tokens each plus language
> and state), a chunk of $H = 50$ actions of 18 dimensions executed at 50 Hz, 10 Euler steps,
> and an H100 with 990 TFLOP/s bf16 and 3.35 TB/s (all given). Count a pass over $T$ tokens
> through $N$ parameters as $2 N T$ FLOPs and bound each pass below by the larger of its compute
> time and its weight-read time. Give (i) the prefix pass cost, (ii) the cost of the ten expert
> steps (each a pass of 50 tokens through the expert; ignore the cross-attention reads), (iii)
> the total per chunk, the fraction of the chunk's 1.0 s of motion it occupies, and the
> re-planning rate it would allow at `execute 1`, and (iv) the same chunk produced as discrete
> action tokens by the VLM alone, one token per action dimension (900 sequential passes, each
> reading every VLM weight): the FLOPs, the latency bound, and whether it can keep up with the
> 1.0 s the chunk covers. **Deliverable:** the numbers with the formulas, to two significant
> figures, and one sentence on what (iv) says about why FAST [9] and the flow head exist.

**Notice: the flow head learns to *read* grounding fast and to *acquire* it slowly.** This is
the module's second result, and it took six runs to pin down. Trained from Module 2's VLM for
20,000 steps, the flow expert reached 1.00 on every position-shaped instruction and **stayed at
chance on colour for the whole run** (0.36–0.49 at every saved checkpoint), while the token model
trained on the same data for the same steps crossed to 0.94–1.00 (§5). The π0.5 recipe [5],
pre-training with discrete action tokens and post-training the flow head on top, is the fix:
with the ViT, merger and LM of the released token model and 6,000 steps for the expert (backbone
unfrozen), colour is at 0.91 after 1,000 steps, 0.99 from 4,000 and 1.00 / 0.96 at the end
(training / held-out templates), which is the released π0 checkpoint. Two controls sharpen the
reading. The same post-training on the *autoregressive* token backbone, the run that §5 shows
caught in the middle of its colour transition (0.94 / 0.72), ends at chance (0.45 / 0.52): a
binding that has just appeared does not survive six thousand steps of a new head pulling on
the LM. And the architectural variable we suspected, whether the expert gets a readout
position after the text (`<|action|>` in its prefix) or even the LM's final hidden state there
(`--readout-embed`, Octo's readout token feeding its head [6]), changes nothing within noise:
the three variants on the parallel backbone are at 1.00 / 0.98, 1.00 / 0.98 and 0.99 / 0.98.
The hypothesis "the expert cannot see the last layer's computation in the per-layer keys and
values" was wrong, and it was one mask away from being wrong, which is the cheapest kind.

What is left is the gradient path. The token head puts the action loss directly on the
hidden state at the action position; the flow head reaches the LM only through the keys and
values of the prefix, with an MSE on noised action chunks that is dominated, at the high
noise levels eq. 7 favours, by predicting the noise. Position-shaped instructions survive this
because they are learned in the first few thousand steps regardless (above 0.9 at step 1,000,
1.00 by 3,000–4,000, in every run of Figure 4); the slow, plateau-then-switch
acquisition of attribute binding does not happen in 20,000 steps under the weaker signal,
though reading a binding the backbone already has takes a few hundred. That is also a fair
description of why π0.5 and FAST [9] exist: Physical Intelligence reports that discrete-token
pre-training transfers language following to the flow policy better and faster than flow
matching from scratch. For your own systems the operational rule is the same as §5's: train
the cheap head first, confirm the capability by kind, then attach the expensive head to a
backbone that has finished learning.

The flow-time distribution is the one place Module 8 simplified π0 and this section does not;
swap `sample_flow_time` for `torch.rand` and you will measure how little it matters on five
discrete actions, and read π0's appendix for why it matters at 50 steps of 18 continuous
dimensions.

---

## §5 Experiments

```bash
python -m nano_everything.vla.train prepare                                    # 400k scenes, 2.8M rows, 1 min on CPU
python -m nano_everything.vla.train train --model openvla --parallel --out openvla --save-every 1000 --keep-ckpts  # 20 min
python -m nano_everything.vla.train train --model pi0 --init-from data/vla/runs/openvla/final.pt --steps 6000 --out pi0  # 6 min
python -m nano_everything.vla.train train --model openvla --out vision_only --no-text               # the baseline
python -m nano_everything.vla.train eval --baselines --ckpt openvla=data/vla/runs/openvla/final.pt \
    --ckpt pi0=data/vla/runs/pi0/final.pt --ckpt vision_only=data/vla/runs/vision_only/final.pt --execute 1 chunk
python -m nano_everything.vla.train curve --run openvla --run pi0@20000 --fig modules/15_vla/results/grokking.png
```

**Data.** 400,000 scenes, three quarters with two squares, instruction kinds in rotation, all
avoiding the 150 held-out pairs; 2,769,058 rows. Twenty thousand steps of batch 256 draw 5.12M
rows with replacement, so a row is seen about 1.8 times on average and about one row in six is
never seen (the arithmetic is §1 (b)). Four evaluation sets of 200 scenes on held-out layouts:
*plain* (one square, training templates), *paraphrase* (one square, held-out templates),
*ambiguous* (two squares, training templates), *ambiguous paraphrase* (two squares, held-out
templates).

**Model and recipe.** The backbone is Module 2's released VLM, all of it: the 6-layer d=384 ViT
and the merger (14.0 M) and the 4-layer d=512 LM (22.7 M) that was fine-tuned on COCO captions,
with six new vocabulary rows. This is the OpenVLA / π0 starting point, a VLM that already
connects words to pixels. The token model trains in one stage with everything unfrozen: AdamW,
LM at 1e-4 and the rest at 3e-4, 200 warmup steps, cosine to 10%, bf16, clipping at 1.0, batch
256, 20,000 steps, parallel decoding; about 20 minutes alone on an H200. The π0 model is
**π0.5's two-stage recipe**: its ViT, merger and LM are the trained token model's (`--init-from`),
and the 4-layer, width-256 expert (4.4 M) is trained on top for 6,000 steps with the same
optimiser, backbone included. Why not the one-stage flow recipe is the subject of §4's Notice
and the ablation table in `results.md`.

> **Problem (comparison): Reproduce the table and read it (2 + 1 points)**
>
> (a) Run the released recipes above and the baselines (2 points). **Deliverable:**
> `modules/15_vla/results.md` with the main table (success on the four sets for random, the BFS
> oracle, Module 8's state BC, vision-only, both token models and both flow models), the
> per-kind table, and three sentences: which cells test the vision encoder, which test the
> language, and which of the two heads you would choose for a discrete action space and why.
>
> (b) *Written: what the table can and cannot resolve* (1 point). Each cell is a rate over
> $n = 200$ scenes with standard error $\sqrt{p(1-p)/n}$. Give the standard error at $p = 0.5$,
> $0.9$ and $0.98$, then the standard error of the difference and the number of standard errors
> between the autoregressive token run and the released token run on the ambiguous-paraphrase
> set (0.91 against 0.99) and between the released flow and token models on the same set (0.98
> against 0.99). **Deliverable:** the three standard errors, the two gaps in units of their
> standard error, and one sentence on which of the two gaps the table resolves.

**The table.** Success within the budget on the four sets, 200 scenes each; the strict rate
(`steps ≤ BFS + 2`), the wrong-square rate and the per-kind breakdown are in
`modules/15_vla/results.md`:

| policy | plain | paraphrase | ambiguous | ambiguous paraphrase |
|---|---|---|---|---|
| random | 0.03 | 0.01 | 0.02 | 0.03 |
| BFS oracle | 1.00 | 1.00 | 1.00 | 1.00 |
| Module 8 state BC (handed the target as a goal image) | 0.98 | 0.98 | 0.98 | 0.99 |
| vision-only (same VLA, instruction dropped) | 1.00 | 1.00 | 0.43 | 0.45 |
| OpenVLA-style tokens, parallel decoding (released) | 1.00 | 1.00 | 1.00 | 0.99 |
| OpenVLA-style tokens, autoregressive | 1.00 | 1.00 | 0.98 | 0.91 |
| π0-style flow expert, one stage from the VLM, 20k steps | 1.00 | 1.00 | 0.82 | 0.83 |
| π0-style flow expert, post-trained on the token backbone (released) | 1.00 | 1.00 | 1.00 | 0.98 |

Plain and paraphrase are solved by every policy that can see the square, including the
vision-only one, so they test the mechanics (encoder, chunk decoding, closed-loop control) and
nothing about language. The ambiguous sets are where the instruction matters: the vision-only
baseline is at chance, and both released VLAs reach the instructed square on held-out layouts
with held-out phrasings, matching the Module 8 policy that is handed the answer. The two rows
below 0.95 are the two models that had not finished learning one thing, and the per-kind table
says which: on coordinate and quadrant instructions all six VLA rows are at 1.00; the
autoregressive token run is at 0.94 / 0.72 on colour (training templates / held-out templates),
the one-stage π0 at 0.48 / 0.51, chance.

**Notice: the shortcut comes first; attribute binding arrives ten thousand steps later.** This
is the module's first result, and the first version of the recipe did not have it. Trained for
6,000 steps, the token model was at 1.00 on plain and paraphrase and at 0.82 on the ambiguous
set, and the breakdown by kind explained the 0.82 exactly: coordinates 1.00, quadrants 1.00,
**colour 0.46**, chance. The policy had learned "walk to the nearer square" (73% of its
wrong-square episodes ended on the nearer one) and every position-shaped instruction, and
ignored the colour word. It was not a data problem: a 400k-scene set, a set with *only*
two-square colour scenes, a higher LM learning rate, initialising the LM from the VLM instead
of the base text model, and even dense supervision (the instruction as a question, "row r
column c" as a text answer, 2,000 steps) all stayed at chance on colour. It was not an
information problem either: a linear probe reads the colour of a square off its merged image
token with 100% accuracy at initialisation. Then one run was left to go for 20,000 steps
instead of 6,000, and colour went from chance at step 10,000 to 0.99 at step 15,000.

![Figure 4](results/grokking.png)

*Figure 4. Success by instruction kind on the ambiguous set over the saved checkpoints of
four runs (left) and their training loss (right). Positions are above 0.9 at the first saved
checkpoint (step 1,000) and at 1.00 by step 3,000–4,000 in every run. Colour sits at chance for
between twelve and sixteen thousand steps and then switches on over two to four thousand: the
ViT-from-scratch token run crossed
between steps 12k and 14k, the released-recipe autoregressive run started at 16k and was at
0.94 when its schedule ended at 20k (the 0.98 / 0.91 row of the table: a run caught
mid-transition), and the one-stage flow model never crossed; the post-trained expert, plotted
after step 20,000, is at 0.91 one thousand steps in. The token runs' training loss sits on a
plateau near 0.03 until the transition and then falls two orders of magnitude.*

Why would this be hard? §1's Notice has the mechanism. A position-conditioned lookup ("the
square at row 3") is cheap under rotary embeddings; an attribute-conditioned lookup ("the
green square") requires the attention scores between a word's query and image tokens' keys to
align along a colour direction that nothing in the pretrained LM has ever had to use, and
until it aligns, the loss landscape is dominated by rows where the nearest-square shortcut is
right. The capability appears as a phase transition after a long plateau, the pattern Power et
al. named grokking [10] and Liu et al. traced to the loss landscape [11], and its onset step
varies by thousands between runs of the same recipe. Three things to carry into your own
training. *Report capabilities by kind*, not by aggregate: 0.82 looked like "mostly works";
0.46 on one kind said "does not work at all". *A loss plateau at a small value is not
convergence*: the plateau here was at 0.03, below what most training logs would flag, and the
loss had two more orders of magnitude to fall. And *the real systems are not immune*: RT-2 and
π0.5 co-train with web VQA and captioning data precisely so that word-to-pixel binding is
*inherited* rather than learned from robot data, and RT-2's ablation (§4.3 of [1]) shows that
fine-tuning on robot data alone, without the web mixture, loses generalisation to unseen
objects and backgrounds; Appendix B says how to add that co-training here.

**Notice: the baselines are the table's calibration.** The vision-only model is the same
token network trained with `--no-text` (autoregressive decoding, as the ablation table in
`results.md` records); it is perfect on plain scenes and at chance on ambiguous
ones, which is what proves the ambiguous sets measure language and not vision. The Module 8
behaviour-cloning policy is Module 8's released checkpoint run unchanged on these scenes with
the instructed square rendered as its goal image: it is the "instruction already resolved to a
position" upper bound, and it says that once grounding is done the control problem is solved
by a CNN of 0.64 M parameters (counted from `data/decision/ckpt/bc.pt`). The random policy at
0.01–0.03 is the floor. Without these three rows the
VLA rows would be unreadable.

---

## Try it

`bash scripts/download_checkpoints.sh vla` puts the two released models at
`data/vla/ckpt/openvla.pt` and `data/vla/ckpt/pi0.pt` (plus `vision_only.pt`, the baseline);
`play` defaults to them and runs on CPU in a few seconds per episode, of which 0.3–0.5 s is
inference and the rest is loading the model and writing the GIF. `--layout N` seeds the
scene (start and squares), `--ambiguous` draws two squares, `--instruction` is free text: a
colour word, "row R column C", or a corner. If the text does not already fit one of the drawn
squares the script recolours or moves the target so it does, and prints how it resolved the
instruction, so every episode is graded against a definite square. `--execute chunk` runs the
chunk open loop; `--flow-steps` sets π0's Euler steps. The script prints the map (`S` start, `G`
target, `*` the path), the instruction's token ids, every decoded chunk with the step it was
decoded at, the executed actions, the path, and the verdict against BFS, and writes a GIF
(instruction in amber, actions and verdict in green, one frame per step).

```bash
python -m nano_everything.vla.train play --model openvla --instruction "go to the green square" --layout 7 --ambiguous
python -m nano_everything.vla.train play --model pi0 --instruction "go to the green square" --layout 7 --ambiguous
python -m nano_everything.vla.train play --model pi0 --instruction "step onto the orange block" --layout 12 --ambiguous
python -m nano_everything.vla.train play --model openvla --layout 5 --ambiguous --execute chunk   # open-loop chunks, generated instruction
```

Real output of the first command with the released OpenVLA-style checkpoint:

```
     0 1 2 3 4 5 6 7
  0  . . . . . # . .
  1  . . . # . . . .
  2  . . . # . . # .
  3  . . . # . . . .
  4  . . . . . # * G
  5  . # . . . # * .
  6  . # . . . # * .
  7  . . . S * * * .
scene      : agent at (7, 3); squares: green at (4, 7), purple at (5, 3)   (--layout 7 --ambiguous)
instruction: "go to the green square"  → target green at (4, 7), BFS optimum 7 steps, budget 14
model      : openvla (OpenVLA-style, actions as tokens; chunk 4, parallel, execute 1, history 1) on cpu
instr ids  : [6203, 266, 263, 1064, 2839]
  t=0  pos (7, 3)  chunk: right right right up   → execute 1
  t=1  pos (7, 4)  chunk: right right up up   → execute 1
  t=2  pos (7, 5)  chunk: right up up up   → execute 1
  t=3  pos (7, 6)  chunk: up up up right   → execute 1
  t=4  pos (6, 6)  chunk: up up right stay   → execute 1
  t=5  pos (5, 6)  chunk: up right stay stay   → execute 1
  t=6  pos (4, 6)  chunk: right stay stay stay   → execute 1
actions    : right right right up up up right
path       : (7, 3) -> (7, 4) -> (7, 5) -> (7, 6) -> (6, 6) -> (5, 6) -> (4, 6) -> (4, 7)
result     : SUCCESS in 7 steps (1.00 x BFS); 0.3s of inference
gif        : data/vla/play/openvla_L7a_go_to_the_green_square.gif
```

The GIFs below are copies of what `play` writes under `data/vla/play/`:

![](results/openvla_L7a_go_to_the_green_square.gif)

Read the chunks against the path (Figure 2 draws them). Every chunk is a full four-step plan
from the current frame (`right right right up`), only its first action is executed, and the
next frame produces a plan that is the previous one shifted by one, which is what a consistent
policy under receding-horizon control looks like; the last chunks end in `stay`, the expert's
parking action. The purple square is two steps from the agent and the green one seven: a
policy that walks to the nearest square, which is what every model in §5 is before its colour
transition, turns up instead of right here.

The same scene with `--model pi0` (ten Euler steps of the flow expert per chunk, then argmax):

```
     0 1 2 3 4 5 6 7
  0  . . . . . # . .
  1  . . . # . . . .
  2  . . . # . . # .
  3  . . . # . . . .
  4  . . . . . # * G
  5  . # . . . # * .
  6  . # . . . # * .
  7  . . . S * * * .
scene      : agent at (7, 3); squares: green at (4, 7), purple at (5, 3)   (--layout 7 --ambiguous)
instruction: "go to the green square"  → target green at (4, 7), BFS optimum 7 steps, budget 14
model      : pi0 (pi0-style, flow-matching action expert; chunk 4, 10 Euler steps, execute 1, history 1) on cpu
instr ids  : [6203, 266, 263, 1064, 2839]
  t=0  pos (7, 3)  chunk: right right right up   → execute 1
  t=1  pos (7, 4)  chunk: right right up up   → execute 1
  t=2  pos (7, 5)  chunk: right up up up   → execute 1
  t=3  pos (7, 6)  chunk: up up up right   → execute 1
  t=4  pos (6, 6)  chunk: up up right stay   → execute 1
  t=5  pos (5, 6)  chunk: up right stay stay   → execute 1
  t=6  pos (4, 6)  chunk: right stay stay stay   → execute 1
actions    : right right right up up up right
path       : (7, 3) -> (7, 4) -> (7, 5) -> (7, 6) -> (6, 6) -> (5, 6) -> (4, 6) -> (4, 7)
result     : SUCCESS in 7 steps (1.00 x BFS); 0.5s of inference
gif        : data/vla/play/pi0_L7a_go_to_the_green_square.gif
```

A template the models never saw in training ("step onto the … block" is held out), on a
two-square scene where the instructed square is again the farther one:

```
     0 1 2 3 4 5 6 7
  0  . . . . . # . .
  1  . . . # . . . S
  2  . . . # . . # *
  3  . . . # * * * *
  4  . . . . G # . .
  5  . # . . . # . .
  6  . # . . . # . .
  7  . . . . . . . .
scene      : agent at (1, 7); squares: orange at (4, 4), green at (7, 6)   (--layout 12 --ambiguous)
instruction: "step onto the orange block"  → target orange at (4, 4), BFS optimum 6 steps, budget 12
model      : pi0 (pi0-style, flow-matching action expert; chunk 4, 10 Euler steps, execute 1, history 1) on cpu
instr ids  : [6843, 2453, 263, 1760, 1262]
  t=0  pos (1, 7)  chunk: down down left left   → execute 1
  t=1  pos (2, 7)  chunk: down left left left   → execute 1
  t=2  pos (3, 7)  chunk: left left left down   → execute 1
  t=3  pos (3, 6)  chunk: left left down stay   → execute 1
  t=4  pos (3, 5)  chunk: left down stay stay   → execute 1
  t=5  pos (3, 4)  chunk: down stay stay stay   → execute 1
actions    : down down left left left down
path       : (1, 7) -> (2, 7) -> (3, 7) -> (3, 6) -> (3, 5) -> (3, 4) -> (4, 4)
result     : SUCCESS in 6 steps (1.00 x BFS); 0.5s of inference
gif        : data/vla/play/pi0_L12a_step_onto_the_orange_block.gif
```

One scene is an anecdote. `modules/15_vla/make_showcase.py` plays both released models on 128
held-out scenes, 32 per evaluation set, grades each episode with the objective check
*instructed square reached with steps ≤ BFS + 2*, and keeps four scenes by fixed rules (the
longest both-pass scene of each set, with the ambiguous one chosen among scenes whose other
square is nearer, and a one-model failure for the last set if there is one). Over all 128,
the token model passed 128 of 128 and the flow model 127 of 128 (one wrong square on a
held-out colour paraphrase, which the selection rule then keeps as the fourth row), against 98
of 128 for the vision-only baseline, 128 for Module 8's state policy and 5 for random (the full
table and the failure are in `results/showcase.md`):

![](results/showcase_gallery.gif)

*Figure 5. The showcase gallery: four held-out episodes chosen by the fixed rules above, both
released models side by side, instruction in amber and the verdict in green.*

---

## Appendix A: how this maps to the real system

Named systems: RT-2 (Google DeepMind 2023), OpenVLA and OpenVLA-OFT (Stanford 2024–2025),
π0 and π0.5 (Physical Intelligence 2024–2025), Octo (2024), ACT (2023), FAST (2025). Verdicts:
SAME = the mechanism matches up to scale; SIMPLIFIED = same mechanism, a real-system detail
dropped (what the real one is); OMITTED = the real system has a component with no counterpart
here (why).

| Component | This module (`vla/reference.py`) | Real system, and where it lives | Verdict |
|---|---|---|---|
| Environment and data (§1) | BlockWorld rendered at 112×112, 1–2 coloured squares; 400k BFS episodes; template instructions with held-out paraphrases | RT-2: the RT-1 teleoperated episodes with language annotations; OpenVLA: Open X-Embodiment (970k episodes); π0: 10k hours of teleoperation; instructions are free-form annotations | SIMPLIFIED: a toy world with an exact oracle so that success is a fact, not a judgment; BFS experts instead of humans; templates instead of annotations |
| Observation (§1) | one 112×112 frame, 16 image tokens; optionally the previous frame too | OpenVLA: one 224×224 image, 256 tokens; π0: 2–3 cameras at 224×224 plus proprioceptive state; RT-2: one image | SIMPLIFIED (resolution, cameras); OMITTED: proprioception (the grid state is in the pixels) |
| Vision encoder and projector (§2) | Module 2's ViT (6 layers, d=384, 2-D RoPE) and 2×2 merger, from the released VLM | OpenVLA: DINOv2 + SigLIP features concatenated, 2-layer MLP projector (Prismatic); π0: PaliGemma's SigLIP-So400m with a linear projector; RT-2: PaLI-X's ViT-22B | SAME mechanism (pretrained encoder, learned projector, tokens into the LM); SIMPLIFIED: scale and the from-scratch Module 2 encoder (`modules/02_vlm/README.md` Appendix A) |
| Language model and init (§2, §5) | Module 2's 4-layer d=512 LM, already fine-tuned on captions; `--lm-init base` ablates to the text-only LM | OpenVLA: Llama-2 7B inside the Prismatic VLM; π0: Gemma 2B inside PaliGemma; RT-2: PaLI-X / PaLM-E | SAME: start from the complete VLM |
| Action vocabulary (§2) | 5 discrete actions as 5 new tokens plus `<|action|>`, appended after the vision tokens | RT-2: 256 bins per dimension written as text (PaLI-X: existing number tokens; PaLM-E: the 256 least frequent tokens overwritten); OpenVLA: the 256 least-used Llama tokens overwritten, 7 tokens per step | SIMPLIFIED: appended rather than overwritten (we own the tokenizer); actions are natively discrete so there is no binning |
| Action loss (§2) | next-token cross-entropy on the action tokens only | OpenVLA: "evaluating the cross-entropy loss on the predicted action tokens only" (Kim et al. 2024 §3); RT-2 likewise | SAME |
| Decoding (§2, §3) | greedy, constrained to the action tokens; `K` passes (`ar`) or one pass with placeholders (`parallel`) | RT-2 / OpenVLA: autoregressive greedy, RT-2 constrained to valid action tokens; OpenVLA-OFT: parallel decoding of empty action embeddings with bidirectional attention among them and an L1 regression head (Kim et al. 2025 §IV-B) | SAME (ar); SIMPLIFIED (parallel: causal mask kept, token head instead of L1) |
| Chunking and execution (§3) | `K = 4`, execute 1 (receding horizon) or `K` (open loop); 1 or 2 frames | OpenVLA-OFT: K = 8 (LIBERO) / 25 (ALOHA), executed open loop; π0: 50-step chunks at 50 Hz, 25 executed before re-planning; ACT: 100 with temporal ensembling; Diffusion Policy: predict 16, execute 8 | SAME mechanism; chunk lengths are a function of control frequency |
| Action expert (§4) | 4 layers of width 256, q/k/v projected to the LM's 16×32 attention width, one block per LM layer attending to that layer's prefix keys/values; prefix never sees actions; the prefix ends with the `<|action|>` readout token | π0: a 300M-parameter Gemma-shaped expert of width 1024 beside the 3B VLM; "mixture of experts" attention where action tokens attend to prefix keys/values at each layer with a blockwise mask (Black et al. 2024 §IV and Appendix B, "Attention mask"; openpi `models/gemma.py`); the prefix is image + language (+ the state token) | SAME; SIMPLIFIED: π0's prefix is bidirectional (PaliGemma) and ours is causal, as Module 2's is; `--no-readout` / `--readout-embed` are the variants of the §4 Notice (no measurable difference) |
| Action token inputs (§4) | `action_in(x_t)` concatenated with a sinusoidal time embedding → `Linear → SiLU → Linear`; positions continue the text counter | π0 `embed_suffix`: the same (openpi `models/pi0.py`); RoPE positions continue after the prefix | SAME |
| Flow matching (§4) | eqs. 6–7 and 9: `x_t = t·ε + (1−t)·x₀`, target `ε − x₀`, `t ~ Beta(1.5, 1)` scaled into `0.001 ≤ t < 1`, 10 Euler steps | π0: identical up to the time convention (the paper's τ is our `1 − t`; Black et al. 2024 §IV and Appendix B; `s = 0.999`, 10 steps) | SAME |
| Action space of the flow head (§4) | centred one-hot in `{−1, +1}^5` per step, argmax at execution | π0: continuous joint targets normalised to the unit interval, 18 dimensions with zero padding | SIMPLIFIED: the relaxation exists because our actions are discrete (Module 8 §5 explains the cost) |
| Recipe (§5) | tokens: one stage, everything trains, 20k steps, AdamW 3e-4 / 1e-4; π0: the token model's ViT, merger and LM, then 6k steps of flow post-training with everything training | OpenVLA: full fine-tuning of the VLM for 27 epochs on 64 A100s, then LoRA per robot; π0: pre-training on the cross-embodiment mixture, then post-training per task; **π0.5: pre-training with discrete FAST action tokens, then flow-matching post-training** (Intelligence et al. 2025 §IV); RT-2: co-fine-tuning with the original web mixture | SAME for π0.5's two stages (ours uses the 5 native tokens where π0.5 uses FAST's DCT tokens); SIMPLIFIED (scale); OMITTED: web-data co-training (the §5 Notice says what it would buy) |
| Evaluation (§3, §5) | eq. 5: success within `max(4, ⌈2 × BFS⌉)`, strict `≤ BFS + 2`, wrong-square rate; held-out layouts, held-out paraphrases, two-square scenes; 200 scenes per cell | success rate over real-robot trials (tens per task); LIBERO / SIMPLER simulators for OpenVLA-OFT; language-following probes in RT-2 ("emergent" evaluations) and π0.5 | SIMPLIFIED: the protocol is the robot one, the oracle is ours |

Where to read the real code and papers, by section:

| Section | Where to read next |
|---|---|
| §2 | Brohan et al. 2023 (RT-2) [1], §3 on action tokens and co-fine-tuning; Kim et al. 2024 (OpenVLA) [2], §3 on the action tokenizer and the loss |
| §3 | Kim et al. 2025 (OpenVLA-OFT) [3] on parallel decoding, chunking and the L1 head, Table II for the latencies of §2 (b); Zhao et al. 2023 (ACT) [7] on why chunks; Ross et al. 2011 [15] on compounding error |
| §4 | Black et al. 2024 (π0) [4] §IV, Appendix B (architecture, the Beta time sampler, the attention mask) and Appendix D (inference: the cached prefix, 25 of 50 actions executed); the openpi code for the attention layout; Physical Intelligence 2025 (π0.5) [5] for co-training and discrete-token pre-training; Ghosh et al. 2024 (Octo) [6] for the readout token; Pertsch et al. 2025 (FAST) [9] for why tokens train faster than flow; Lipman et al. 2022 [14] for flow matching |
| §5 | Power et al. 2022 (grokking) [10]; Liu et al. 2022 [11] on the mechanics of delayed generalisation; the RT-2 "emergent capabilities" evaluations for what web co-training buys |

## Appendix B: extensions

- **Web-data co-training (RT-2, π0.5).** The §5 plateau is the clearest argument for it. Mix
  batches of (image, question, text answer) into training, with the question "which square is
  green" and the answer "row 3 column 1" built from the same scene generator, and plot the
  colour curve again. The `build_batch` layout already supports text targets after the
  prefix; the experiment is a data mix and a loss mask, about 40 lines.
- **Test the gradient-path explanation of the §4 Notice.** (i) Train the one-stage flow model
  for 40,000 steps: does colour arrive late rather than never? (ii) Add a token head on the
  backbone during flow training (π0.5's joint discrete-token and flow objective) and see whether
  the plateau shortens. (iii) Make the prefix bidirectional for the flow model (PaliGemma's
  prefix-LM mask). Each is one config change and one run.
- **Continuous actions.** Replace the one-hot relaxation by a 2-D displacement per step and
  the token head by 256 bins per dimension, and the π0 head becomes the natural fit; this is
  where the flow expert's advantage over tokens lives (the π0-FAST against π0 comparison in
  Pertsch et al. 2025 [9]), and where the
  quantisation error of binning (bin width $2/256$, maximum error $1/256$ of the range) starts
  to matter.
- **OFT's L1 head and bidirectional action attention.** Parallel decoding is here; the
  regression head and lifting the causal mask among the action slots are each a few lines.
- **Proprioception and multiple cameras.** π0 feeds the joint state as a token and two or
  three images; `history=2` is the two-image path, a state token is one embedding.
- **Serve it with Module 1 (`modules/01_engine/README.md`).** Autoregressive chunk decoding wants a KV cache; the engine's
  prefill-with-image-embeddings extension from Module 2's Appendix B applies unchanged, and
  §2 (b)'s accounting says what it buys.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 scenes_and_language | 3 | 2 (b) | 5 |
| §2 action_tokens | 4 | 2 (b) | 6 |
| §3 chunking_protocol | 3 | 2 (b, c) | 5 |
| §4 action_expert | 4 | 4 (b, c) | 8 |
| §5 comparison | 2 | 1 (b) | 3 |
| **Total** | **16** | **11** | **27** |

Code points are earned by the `-k` groups passing with `VLA_IMPL=skeleton`; written points by
matching Appendix D within rounding (or a correct alternative derivation).

## Appendix D: answers to the written problems

<details><summary>Problem (scenes_and_language) part (b): observation tokens and the data budget</summary>

**(i)** Eq. 1 with $S = 112$, $p = 14$, $m = 2$: $(112 / 28)^2 = 16$ tokens. OpenVLA, $S = 224$,
$m = 1$: $(224 / 14)^2 = 256$ tokens, 16× ours. π0 with three images: $3 \cdot 256 = 768$
tokens, 48× ours.

**(ii)** Rows per scene: $2{,}769{,}058 / 400{,}000 = 6.92$; since a scene contributes
$d_{\text{BFS}} + 1$ rows, the mean BFS length is $5.92 \approx 5.9$. Rows drawn:
$20{,}000 \cdot 256 = 5{,}120{,}000 = 5.1 \times 10^6$. Mean draws per row:
$5{,}120{,}000 / 2{,}769{,}058 = 1.85 \approx 1.8$. Never drawn: $`e^{-1.85} = 0.157 \approx 16\%`$,
about 440,000 rows. (The first draft of this handout said "no row is seen twice"; the
arithmetic says a typical row is seen twice and one in six never.)

</details>

<details><summary>Problem (action_tokens) part (b): control-loop accounting at OpenVLA shapes</summary>

Weights: $7 \times 10^9 \cdot 2$ B $= 14$ GB; reading them once takes $14 / 2000 = 7.0$ ms. A
pass over $T$ tokens costs $2 \cdot 7 \times 10^9 \cdot T$ FLOPs, i.e. $14 T$ GFLOP, or $0.045 T$ ms
at 312 TFLOP/s; it is compute-bound once $T > 156$ tokens and bandwidth-bound below that.

- (i) Autoregressive, one action: prefill over $256 + 32 = 288$ tokens: $4.0 \times 10^{12}$
  FLOPs, $12.9$ ms (compute-bound); six single-token passes: $1.4 \times 10^{10}$ FLOPs each,
  $0.045$ ms of compute but $7.0$ ms of weight reads. Total 7 passes, $4.1 \times 10^{12}$
  FLOPs, $12.9 + 6 \cdot 7.0 = 55$ ms, at most **18 actions/s**.
- (ii) Parallel, one action: one pass over $288 + 7 = 295$ tokens: $4.1 \times 10^{12}$ FLOPs,
  $13.2$ ms, at most **76 actions/s**.
- (iii) Parallel, $K = 8$: one pass over $288 + 56 = 344$ tokens: $4.8 \times 10^{12}$ FLOPs,
  $15.4$ ms for eight actions, at most **520 actions/s** (65 chunks/s).

| regime | passes | FLOPs | latency bound | actions/s bound | measured [3] |
|---|---|---|---|---|---|
| autoregressive, 7 tokens | 7 | $4.1 \times 10^{12}$ | 55 ms | 18 | 4.2 |
| parallel, $K = 1$ | 1 | $4.1 \times 10^{12}$ | 13 ms | 76 | 15.9 |
| parallel, $K = 8$ | 1 | $4.8 \times 10^{12}$ | 15 ms | 520 | 108.8 |

The measured numbers are 21–23% of the bounds in every row (eager PyTorch, no fused kernels,
a 600M vision encoder not in $N$), and the *ratios* are what the roofline predicts: parallel
decoding removes six bandwidth-bound passes for a 4.2× bound (3.8× measured), and the chunk
divides one compute-bound pass among eight actions for a further 6.9× bound ($8 \cdot 295 / 344$;
6.8× measured, at 17% more latency per pass). The arithmetic per action barely changes between (i) and
(ii); what changes is six sequential weight reads.

</details>

<details><summary>Problem (chunking_protocol) part (b): decodes and wall-clock on the "Try it" episode</summary>

Parallel decoding with `execute 1`: 7 decodes, 7 passes, 0.30 s, so one backbone pass is
$0.30 / 7 = 43$ ms on this CPU. The number of decodes is $\lceil 7 / e \rceil$: 7 for
`execute 1`, 2 for `execute 4`. Passes per decode are 4 (autoregressive) or 1 (parallel).

| | `execute 1` (7 decodes) | `execute 4` (2 decodes) |
|---|---|---|
| parallel | 7 passes, 0.30 s | 2 passes, 0.086 s |
| autoregressive | 28 passes, 1.2 s | 8 passes, 0.34 s |

π0: 7 chunks in 0.5 s is $71$ ms per chunk, one backbone pass (43 ms) plus ten expert steps
(about 2.8 ms each on this CPU): the expert is half the LM's width (256 against 512), a fifth
of its parameters (4.4 M against 22.7 M) and runs over four tokens instead of about forty, so
ten steps of it cost less than one backbone pass.

</details>

<details><summary>Problem (chunking_protocol) part (c): why re-planning bounds the damage of one wrong decision</summary>

Let the agent be at distance $d$ from the goal when the wrong chunk is decoded. Its first $e$
actions each move the agent at most one cell, so after executing them the distance is at most
$d + e$ (a wall or a `stay` can only make the excursion shorter). Every later decision is
optimal, so the agent then needs exactly its current distance, at most $d + e$, more steps. The
episode therefore takes at most $(d_{\text{BFS}} - d) + e + (d + e) = d_{\text{BFS}} + 2e$ steps:
one wrong decision costs at most $2e$ extra steps. The strict criterion allows
$d_{\text{BFS}} + 2$, so it survives one wrong decision only when $2e \le 2$, i.e. $e = 1$. The
budget allows $\lceil 2 d_{\text{BFS}} \rceil - d_{\text{BFS}} = d_{\text{BFS}}$ extra steps (for
$d_{\text{BFS}} \ge 2$, where the $\max$ with 4 in eq. 5 is inactive; every held-out layout has
$d_{\text{BFS}} \ge 2$), so $w$ wrong decisions fit when $2 e w \le d_{\text{BFS}}$, i.e.
$w \le \lfloor d_{\text{BFS}} / 2e \rfloor$.
For $d_{\text{BFS}} = 7$: $e = 1$ tolerates $\lfloor 7/2 \rfloor = 3$ wrong decisions within the
budget (one within strictness); $e = 4$ tolerates $\lfloor 7/8 \rfloor = 0$ (and none within
strictness). This is the compounding-error argument of Ross et al. [15] in miniature: a
policy that acts for $e$ steps without observing lets a single mistake grow linearly in $e$
before it can be corrected, and the receding horizon ($e = 1$) is the cheapest way to keep
every mistake's cost at its minimum of two steps; the §3 ablation shows `execute 4` within
noise of `execute 1` because on this grid the released models' first decision is almost never wrong
(steps ÷ BFS over successes is 1.00 for both released models and at most 1.03 for every VLA
row of `results.md`).

</details>

<details><summary>Problem (action_expert) part (b): the flow-matching chunk objective</summary>

**(i)** $x_t = t\varepsilon + (1 - t) x_0$ is affine in $t$, so $\frac{d x_t}{dt} = \varepsilon - x_0$,
a constant along each path, which is the regression target of eq. 6.

**(ii)** For a squared loss, the minimiser over all functions is the conditional mean:
$v^*(x, t) = \mathbb E[\varepsilon - x_0 \mid x_t = x]$. In a scene with two equally likely
expert chunks $x_0^{(1)}, x_0^{(2)}$, at high noise the velocity points at their average, and
only as $t \to 0$ does $x_t$ reveal which chunk it came from; the learned field splits the noise
into two basins, which is why a flow head can represent a multimodal chunk distribution and an
argmax token head cannot.

**(iii)** At $t = 1$, $x_1 = \varepsilon$. One Euler step of eq. 9 with $S = 1$ and the exact conditional
velocity $v = x_1 - x_0 = \varepsilon - x_0$ gives $x_1 - 1 \cdot (\varepsilon - x_0) = x_0$: from any
noise, exactly the data. (This is what `test_sample_actions_direction_and_start` checks, and
it is why the straight path makes few-step sampling work.)

**(iv)** Beta(1.5, 1) has density $p(t) = \frac{\Gamma(2.5)}{\Gamma(1.5)\Gamma(1)} t^{0.5} = 1.5\sqrt{t}$
on the unit interval. CDF: $F(t) = t^{1.5}$. Inverse: $t = u^{1/1.5} = u^{2/3}$, then
$`0.999\,t + 0.001`$ keeps it in $0.001 \le t < 1$ (eq. 7). Mean: $\alpha / (\alpha + \beta) = 1.5 / 2.5
= 0.6$. $P(t > 0.5) = 1 - 0.5^{1.5} = 1 - 0.354 = 0.65$ (the test asserts more than 0.6).

</details>

<details><summary>Problem (action_expert) part (c): control-loop accounting at π0 shapes</summary>

VLM weights $6.0$ GB (read in $6.0 / 3350 = 1.8$ ms); expert weights $0.60$ GB (read in
$0.18$ ms).

- (i) Prefix pass: $2 \cdot 3 \times 10^9 \cdot 800 = 4.8 \times 10^{12}$ FLOPs, $4.8$ ms at
  990 TFLOP/s (compute-bound; the weight read is 1.8 ms).
- (ii) One expert step over 50 tokens: $2 \cdot 3 \times 10^8 \cdot 50 = 3.0 \times 10^{10}$ FLOPs,
  $0.03$ ms of compute, but $0.18$ ms of weight reads: bandwidth-bound. Ten steps:
  $3.0 \times 10^{11}$ FLOPs, $1.8$ ms.
- (iii) Per chunk: $5.1 \times 10^{12}$ FLOPs and about $6.6$ ms, which is $`0.66\%`$ of the 1.0 s of
  motion the 50-step chunk covers at 50 Hz ($1.0 \times 10^{11}$ FLOPs per action). At `execute 1`
  the loop could re-plan at up to $1 / 6.6$ ms $\approx 150$ Hz, three times the control rate;
  π0 executes 25 actions open loop (0.5 s) for smoothness and robot-side latency, not because
  inference is the bottleneck.
- (iv) Discrete tokens through the VLM: $50 \cdot 18 = 900$ action tokens, each a sequential
  pass through $3 \times 10^9$ parameters. FLOPs: prefix $4.8 \times 10^{12}$ plus
  $900 \cdot 6 \times 10^9 = 5.4 \times 10^{12}$, total $1.0 \times 10^{13}$ ($2.0 \times 10^{11}$
  per action, twice the flow head's). Latency: $4.8 + 900 \cdot 1.8 = 1{,}600$ ms $\approx 1.6$ s
  for a chunk that covers 1.0 s of motion: the policy falls behind the robot it controls.

The 900 sequential, bandwidth-bound passes are the problem, not the arithmetic: FAST [9]
attacks the count (a DCT plus byte-pair encoding compresses a chunk into far fewer tokens than
one per dimension per step), and the flow head attacks the sequence (ten passes of a 300M expert, each
reading 0.6 GB, replace 900 passes of a 3B model, each reading 6 GB).

</details>

<details><summary>Problem (comparison) part (b): what the table can and cannot resolve</summary>

$\sqrt{p(1-p)/200}$: at $p = 0.5$, $0.035$; at $p = 0.9$, $0.021$; at $p = 0.98$, $0.0099$.
Autoregressive 0.91 against released 0.99 on the ambiguous-paraphrase set: standard errors
$0.020$ and $0.0070$, difference $0.08$ with standard error $\sqrt{0.020^2 + 0.0070^2} = 0.021$,
i.e. $3.7$ standard errors: resolved, and the per-kind table says it is all colour (0.72
against 0.99). Released flow 0.98 against released tokens 0.99: standard errors $0.0099$ and
$0.0070$, difference $0.01$ with standard error $0.012$, i.e. $0.8$ standard errors: not
resolved; the two released models are indistinguishable at $n = 200$, and the showcase's
127 / 128 against 128 / 128 says the same.

</details>

## References

1. A. Brohan et al. *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.* arXiv:2307.15818, 2023. https://arxiv.org/abs/2307.15818
2. M. J. Kim et al. *OpenVLA: An Open-Source Vision-Language-Action Model.* arXiv:2406.09246, 2024. https://arxiv.org/abs/2406.09246
3. M. J. Kim, C. Finn, P. Liang. *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success.* RSS 2025, arXiv:2502.19645. https://arxiv.org/abs/2502.19645
4. K. Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* RSS 2025, arXiv:2410.24164, 2024. https://arxiv.org/abs/2410.24164
5. Physical Intelligence, K. Black et al. *π0.5: a Vision-Language-Action Model with Open-World Generalization.* arXiv:2504.16054, 2025. https://arxiv.org/abs/2504.16054
6. Octo Model Team, D. Ghosh et al. *Octo: An Open-Source Generalist Robot Policy.* arXiv:2405.12213, 2024. https://arxiv.org/abs/2405.12213
7. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.* RSS 2023, arXiv:2304.13705. https://arxiv.org/abs/2304.13705
8. C. Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023, arXiv:2303.04137. https://arxiv.org/abs/2303.04137
9. K. Pertsch et al. *FAST: Efficient Action Tokenization for Vision-Language-Action Models.* arXiv:2501.09747, 2025. https://arxiv.org/abs/2501.09747
10. A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177, 2022. https://arxiv.org/abs/2201.02177
11. Z. Liu, E. J. Michaud, M. Tegmark. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023, arXiv:2210.01117. https://arxiv.org/abs/2210.01117
12. P. Wang et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191, 2024. https://arxiv.org/abs/2409.12191
13. L. Beyer et al. *PaliGemma: A versatile 3B VLM for transfer.* arXiv:2407.07726, 2024. https://arxiv.org/abs/2407.07726
14. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023, arXiv:2210.02747. https://arxiv.org/abs/2210.02747
15. S. Ross, G. J. Gordon, J. A. Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011, arXiv:1011.0686. https://arxiv.org/abs/1011.0686
