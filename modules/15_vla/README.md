# Module 15: Vision-Language-Action — from Pixels and Instructions to Actions

*Part of [nano-everything](../../README.md), module 15. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

You turn Module 2's vision-language model into a robot policy twice over: once the RT-2 /
OpenVLA way, where actions are tokens the language model emits after the instruction, and
once the π0 way, where a separate "action expert" attends into the VLM and generates a
chunk of actions by flow matching. Both are trained on BFS demonstrations in a rendered
grid world with coloured squares and template instructions, and both are graded closed-loop
in the exact simulator against the BFS optimum, on held-out layouts, on paraphrases never
seen in training, and on two-square scenes where only the language says which square to go
to. Budget: about 600 lines of code, a day for the sections, and about 4 GPU-hours for every
run in the results (the released token model takes 20 minutes on an H200 when it has the GPU
to itself, the released π0 model another 6 minutes on top of it).

---

## 0. Why a researcher should build this

A vision-language-action model (VLA) is a VLM with an action head and a robot-data
fine-tuning recipe. The whole field fits in one design axis, how the *action* leaves the
network, and the two answers now in production are the two models you build:

| System | Backbone | How actions come out | Chunk | Trained on |
|---|---|---|---|---|
| RT-2 (2023) | PaLI-X 55B / PaLM-E 12B | 8 integers per step, each one of 256 bins, written as text tokens | 1 | web data co-fine-tuned with 130k robot episodes |
| OpenVLA (2024) | Llama-2 7B + DINOv2 & SigLIP | 7 action tokens per step, overwriting the 256 least-used Llama tokens | 1 | Open X-Embodiment, 970k episodes |
| OpenVLA-OFT (2025) | same | all `K·7` actions in one **parallel** forward pass, continuous, L1 regression head | 8–25 | per-robot fine-tuning |
| Octo (2024) | ViT from scratch | diffusion head over an action chunk, from a readout token | 4 | 800k episodes |
| π0 (2024), π0.5 (2025) | PaliGemma 3B + a 300M **action expert** | **flow matching** over a 50-step chunk, 10 Euler steps | 50 | 10k hours of teleoperation; π0.5 adds web VQA and discrete-token pre-training |
| ACT (2023) | ResNet + transformer, CVAE | a chunk of 100 joint targets, temporal ensembling | 100 | 50 demos per task |

Two facts organise this table. First, the VLM is the same object in every row; what the
"robot" part adds is an action representation (discrete tokens or a continuous chunk), a
head that produces it (the LM head itself, or a flow/diffusion expert), and a decoding
regime (one action, a chunk executed open-loop, or a chunk re-planned every step). Second,
the thing the VLM is *for* is language grounding: the instruction must change which part of
the image the policy acts on. That is the property you test here, and the results section
is mostly about how hard it is to get.

For someone doing RL on LLM agents, the mapping is direct. An agent's tool call is an
action token sequence emitted after an observation and an instruction; the VLA is that
object with pixels for the observation. The choice between "actions as tokens" and "a
separate action head trained by a different loss" is the same choice as between
text-formatted tool calls and a structured decoding head. And §5's finding, that a policy
can be perfect on every instruction that reduces to a *position* while being at chance on
the one that requires *binding a word to a visual attribute*, is the embodied version of a
benchmark that looks solved until you change the surface form.

**The deliverable is a table**, success rates per scene type for both heads and three
baselines, and a figure of how one capability appears during training. The environment is
`nano_everything/core/blockworld.py` (Modules 7 and 8), rendered here at 112×112 with one 14-pixel
cell per ViT patch, with one or two coloured squares drawn on it.

**Not built here.** Real robots, continuous joint spaces, proprioception, multi-camera input,
teleoperation data, web-data co-training. Appendix A says what each real system does instead
and Appendix B where it would plug in.

---

## 1. Setup

```
nano_everything/core/blockworld.py        ← the shared environment (read it; do not edit it)
nano_everything/vlm/reference.py     ← Module 2's VLM (ViT, merger, M-RoPE); imported, not edited
nano_everything/vla/skeleton.py      ← you implement this (docstrings are the spec)
nano_everything/vla/reference.py     ← full solution
nano_everything/vla/train.py         ← prepare / train / eval / curve / play
modules/15_vla/test_vla.py                 ← the grader, one group per section
modules/15_vla/results.md               ← numbers and figures from the reference runs
modules/15_vla/results/                 ← figures, showcase GIFs, showcase.md
data/vla/ckpt/{openvla,pi0,vision_only}.pt   ← released checkpoints (bash scripts/download_checkpoints.sh vla)
```

```bash
VLA_IMPL=skeleton  python -m pytest modules/15_vla/test_vla.py -q -k "regions or render_scene"   # your code, one section
VLA_IMPL=reference python -m pytest modules/15_vla/test_vla.py -q                                # sanity
python -m nano_everything.vla.train prepare                                                 # 1 minute, CPU
python -m nano_everything.vla.train train --model openvla --parallel --out openvla          # 20 min on one H200
python -m nano_everything.vla.train train --model pi0 --init-from data/vla/runs/openvla/final.pt --steps 6000 --out pi0
python -m nano_everything.vla.train play --model pi0 --instruction "go to the green square" --layout 3 --ambiguous
```

Every test runs on CPU in seconds with a 2-layer d=64 LM and a 2-layer d=32 ViT, except the
GPU-marked one, which trains a small model for a minute. The reference runs need Module 2's
released checkpoint (`data/vlm/ckpt/final.pt`) and the base LM (`data/base/ckpt/tinystories.pt`);
`play` and `eval` only need the released VLA checkpoints.

**The environment, in one paragraph.** `BlockWorld` is the 8×8 grid with fixed walls from
Module 8, with its `transition` and `shortest_path` (BFS) as the dynamics and the oracle. This
module does not use its renderer: §1 draws the grid at 14 pixels per cell (112×112, so one
cell is one ViT patch and the 2×2 merger makes 16 image tokens per frame), with one or two
coloured squares on free cells and the red agent drawn as a smaller square so that a square
it stands on stays visible as a frame. Actions are Module 8's `stay, up, down, left, right`.

---

## §1 Scenes, instructions, and BFS experts

**Background.** Robot VLA data is teleoperation: a human drives the arm while a language
annotation ("put the cup in the sink") is attached to the episode. The two things that make
such a dataset informative are that the instruction *selects* among possible behaviours in
the same scene, and that the test set differs from the training set in ways the policy must
generalise over. We build both properties in. A scene has a start cell, one or two squares
with distinct colours (green, blue, yellow, purple, orange), and an instruction that names
the target one of three ways: by colour ("go to the green square"), by coordinates ("move to
row 3, column 1", 0-based like the maps the play script prints), or by quadrant ("reach the
square in the top left corner"). Each kind has several training templates and a disjoint set
of **held-out templates** that are never used for training. Scenes with one square are
"plain": any policy that walks to the only square is right. Scenes with two squares are
"ambiguous": the image alone is at chance, and the instruction decides. A fixed set of 150
`(start, target)` cell pairs is **held out** from training entirely, so every evaluation
scene is a layout the policy has not seen.

The expert is BFS (`BlockWorld.shortest_path`, deterministic tie-break), and a training row is
one expert step: the frame at step `t`, the instruction, and the next `K` expert actions,
padded with `stay` past the goal (the expert parks, as ACT's "hold" does). Frames are not
stored: a training set of 400k episodes is 240 MB of cell positions, colour indices and token
ids, and the batch is rendered on the GPU by a tensor renderer that is pixel-identical to the
numpy one the simulator uses.

**Spec.** `region_of(cell)` (rows `< 4` are "top", columns `< 4` are "left"); `fill_template`
and its inverse `resolve_instruction` (a colour word, "row R … column C", or a quadrant
phrase → the index of the square meant, `None` if nothing matches exactly one square);
`render_scene(env, pos, objects) → (3, 112, 112) uint8` and `render_batch(walls, pos,
obj_cells, obj_colours)` (slot colour `−1` = empty; must equal `render_scene` pixel for pixel);
`chunk_targets(actions, t, K)`. Provided, read them: `sample_scene` (rejection sampling with
the held-out filter; quadrant instructions require the squares to sit in different quadrants),
`heldout_pairs`, `make_scene_set`, `expert_episode`, `build_dataset`, `frames_to_patches`
(Module 2's CLIP normalisation and `patchify_batch`), `TRAIN_TEMPLATES` / `HELDOUT_TEMPLATES`.

> **Problem (scenes_and_language): 3 points**
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "regions or render_scene or sampling or expert_episode"
> ```
> The template test fills every training and held-out template for both squares of a
> two-square scene and requires `resolve_instruction` to recover the target; the render test
> requires the tensor renderer to match the numpy one exactly, the agent to be recoverable from
> the pixels, and a square under the agent to remain visible.

**Notice.** The three instruction kinds are not equally hard, and the difference is the
subject of §5. "Row 3 column 1" and "top left" are *positions*: the model has to find a square
near a position the text names. "Green" is an *attribute*: the model has to find the square
whose visual content matches a word, wherever it is. In the LM both are attention from a text
token (or the action slot) to image tokens; position-conditioned attention is what rotary
position embeddings make cheap (a query rotated by a position prefers keys at that relative
offset), attribute-conditioned attention needs a learned alignment between a word embedding
and a visual feature. Keep that distinction in mind when you design evaluation sets for your
own agents: a benchmark whose instructions all reduce to positions, ids, or names the model
can copy will not tell you whether it grounds anything.

---

## §2 Actions as tokens (RT-2, OpenVLA)

**Background.** RT-2's insight was that a VLM already knows how to emit tokens after an
image and a prompt, so the only thing a robot policy needs is a vocabulary for actions. RT-2
discretises each of 8 action dimensions into 256 bins and writes the bin numbers as text;
the PaLI-X variant uses the number tokens the tokenizer already has, the PaLM-E variant
*overwrites* the 256 least frequent tokens. OpenVLA does the same with Llama-2 (7 action
tokens per step, the 256 least-used tokens overwritten) and trains with the ordinary
next-token loss restricted to the action tokens. Everything else is the VLM: the images
become tokens through the vision encoder and projector, the instruction is text, and the
action tokens follow.

Ours appends tokens instead of overwriting them. `VLAConfig` extends Module 2's `VLMConfig`
with `<|action|>` (the boundary after the instruction) and one token per discrete action, all
after the three vision tokens, so the embedding table and the LM head grow by six rows. With a
10k tokenizer we own there is nothing to overwrite; the mechanism, *an action is a vocabulary
item the LM head scores*, is RT-2's. The sequence is

```
<|vision_start|> <|image_pad|>×16 <|vision_end|>  go to the green square  <|action|>  a₁ a₂ a₃ a₄
```

with the loss on the four action tokens only. The backbone is Module 2's VLM, but this class
runs the LM loop itself (as the VLM does with the base LM) because it needs two things the VLM's
`forward` does not expose: several frames per sequence (§3) and the per-layer keys and values
of the prefix (§4). With one frame its logits equal `VLM.forward` to float precision, and a
test checks exactly that.

**Spec.** `VLAConfig.action_start_id / first_action_id / action_id(a) / vocab_size`.
`build_batch(instr, actions, cfg, n_img, history, chunk, decode, use_text, action_start)`
builds the whole batch at once from instruction ids padded with `−1`: the image block(s), the
text, `<|action|>`, then either the teacher-forced action tokens (`decode="ar"`) or `<|action|>`
placeholders (`decode="parallel"`, §3), right-padded with eos; `labels` is `IGNORE_INDEX`
everywhere except the K action slots; `prefix_len[b]` is the index of row `b`'s first action
slot. `VLA.backbone(ids, frames)` → `(ln_final(x), [(k, v)] per layer, position ids)` following
the five numbered steps in its docstring (embed, scatter the merged image tokens into the pad
slots, M-RoPE from one template row, the per-layer loop keeping the rotated keys and values).
`VLA.token_loss` is `VLM.loss` on `build_batch`'s labels. `VLA.decode_actions` is greedy: K
forward passes, each taking the argmax over the **action tokens only** (RT-2 and OpenVLA
decode in the full vocabulary; the model never emits anything else, and constraining removes
a failure mode that is not what you are measuring), or one pass in parallel mode.

> **Problem (action_tokens): 4 points**
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "config or build_batch or token_loss or backbone or decode_actions"
> ```
> `test_build_batch_layout_ar_parallel_and_vision_only` pins the token layout for different
> instruction lengths, both decoding modes, two frames, and the vision-only baseline (no
> text). `test_backbone_matches_module2_vlm_forward_exactly` is the key test: with one frame,
> your loop and Module 2's `VLM.forward` must agree to `1e-5`. `test_decode_actions_is_greedy_and_constrained`
> feeds the decoded chunk back in and requires each slot's argmax to reproduce it.

**Notice.** `test_token_loss_counts_only_action_tokens` is the OpenVLA loss: the image prefix
and the instruction are never predicted. That is also why the LM's language ability is not
protected by anything here. Module 2 showed that caption-only fine-tuning destroys the text
prior in a few thousand steps and that mixing text back in repairs it; RT-2's "co-fine-tuning"
with web data and π0.5's co-training on VQA exist for the same reason, and §5 shows a case
where the missing web data costs something more specific than fluency.

---

## §3 Action chunks: how many, and how to execute them

**Background.** A chunk of `K` future actions per decision (ACT, Diffusion Policy, OpenVLA-OFT,
π0) does two things: it lets the policy commit (fewer re-decisions, smoother behaviour), and
it amortises inference (one forward for `K` steps). It costs reactivity: an error inside a
chunk is not corrected until the chunk ends. Module 8 measured this as the open-loop versus
closed-loop gap of chunked BC; here the same knob is `execute`: decode `K`, execute `1` and
re-observe (receding horizon, π0's and OFT's default), or execute all `K` (open loop). A second
knob is how the chunk is *decoded*. Autoregressive decoding (RT-2, OpenVLA) spends one forward
pass per action token. OpenVLA-OFT's parallel decoding feeds `K` empty action embeddings and
reads all `K` predictions from one pass; we implement it as `<|action|>` placeholders at the
action slots, keeping the LM's causal mask (OFT also lifts the mask among the action slots and
regresses continuous actions with an L1 head; Appendix A). The code also takes `history=2`
(the previous frame as a second image block, numbered by M-RoPE as a second image), which is
how π0 feeds several cameras; the grid state is fully observed in one frame, so the released
models use one, as OpenVLA does.

**Spec.** `VLAPolicy.act(frames, idx)`: for the scenes in `idx` whose queue is empty, stack their
last `history` frames (the first step repeats the current one), decode or sample one chunk
per scene, keep the first `execute` actions as the queue, log the full chunk in `chunk_log`;
then pop one action per scene. `run_episodes(policy, env, scenes)` plays every scene in
lockstep with the budget `max(4, ⌈2 × BFS⌉)`, stops a scene when the agent stands on the
instructed square or the budget is spent, and records `opt, steps, budget, success, strict`
(success with `steps ≤ BFS + 2`), `wrong_goal` (ended on the other square), `positions,
actions, chunks`. `summarize` reduces a list of those to rates and the mean `steps / BFS` over
successes.

> **Problem (chunking_protocol): 3 points**
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "policy or protocol"
> ```
> The policy test uses a stand-in model that always returns the same chunk and counts the
> decode calls: `execute=2` must give the pattern `1 2 1 2 1` from three calls, and a scene
> whose queue is non-empty must not be re-decoded while another one is. The protocol test
> places an arrival on step `budget` and on `budget + 1`, checks the `BFS + 2` strictness
> boundary, and checks that walking to the other square is recorded as a wrong goal unless the
> instructed square lies on the way.

**Notice.** Two results in `modules/15_vla/results.md` belong to this section. Parallel decoding is
the released token model: it decodes a chunk in one forward pass instead of four and is at
1.00 / 0.99 on the two-square sets; the autoregressive run of the same recipe is at 0.98 / 0.91,
and §5 explains why that gap is about *when* one capability arrived in each run rather than
about decoding (on every position-shaped instruction both are at 1.00). This is OFT's headline
on a grid where the four actions of a chunk are nearly determined by the state: the gain is
latency, not accuracy, here as there. Open-loop execution of the whole chunk (`execute 4`)
costs nothing on plain scenes and within noise on ambiguous ones, because the only decision
that matters is the first and it is re-made every fourth step. The knob that *does* matter for
a VLA at scale is reactivity versus latency, and the fair way to measure it is wall-clock per
environment step at a fixed success rate, which the `eval` command prints.

---

## §4 π0's action expert: flow matching over the chunk

**Background.** π0 keeps the VLM (PaliGemma) and adds a second, smaller transformer, the
*action expert*, with its own weights, whose tokens are the `K` noisy actions of a chunk. The
two are one network in the attention sense: at every layer, action-expert queries attend to
the concatenation of the VLM's keys and values for the prefix (image and language tokens) and
the expert's own keys and values for the action tokens, with a block mask so that the prefix
never attends to actions. The expert's output is the velocity of a flow-matching model over
the chunk, trained with `τ ~ Beta(1.5, 1)` and sampled with 10 Euler steps. Module 8 built the
same objective with a small MLP conditioned by concatenation (`modules/08_decision/README.md` §5)
and with uniform time; this section is the π0 architecture around it. One detail: the prefix
the expert attends to ends with the `<|action|>` token, where π0's ends with the robot's state
token, so that the expert's positions continue from a boundary rather than from the last text
token; the Notice below reports that it does not matter.

**Spec.** `sample_flow_time(n, generator)`: `Beta(1.5, 1)` by inverse CDF, `t = u^(1/1.5)`,
mapped to `0.999·t + 0.001` (one `torch.rand` draw). `ExpertBlock.forward(x, cos, sin, k_pre,
v_pre, key_mask)`: pre-norm; q/k/v from the expert width `d` to the LM's attention width so
heads line up; rotate q and k with the *continued* text positions; keys and values are
`cat(prefix, own)` with the key-padding mask for the prefix and all-ones for the K action
tokens (bidirectional among themselves); `output_proj` back to `d`; residual; SwiGLU
residual. `ActionExpert.forward(x_t, t, kvs, key_mask, cos, sin, readout)`: tokens are
`action_in(x_t)` concatenated with π0's sinusoidal time embedding, through `Linear → SiLU →
Linear`, plus `readout_in(readout)` broadcast over the K tokens when a readout is given; one
block per LM layer, each reading that layer's `(k, v)`; `action_out(ln_final(h))`.
`VLA.prefix_context(frames, instr)` runs the backbone over image + instruction (+ `<|action|>`
when `readout=True`), returns the per-layer `(k, v)`, the key mask (`arange(T) < prefix_len`),
`cos, sin` for K positions continuing each row's text counter, and the final hidden state at
the last prefix position (or `None`). `VLA.flow_loss`: draw `ε`,
then `t`; `x_t = t·ε + (1−t)·x₀`, target `ε − x₀`, MSE. `VLA.sample_actions`: `x = randn`, then
`steps` Euler steps `x ← x − (1/steps)·v(x, t_i)` from `t = 1` to `0`, prefix encoded once.
Actions are the centred one-hot relaxation of Module 8 (`{−1, +1}^5` per step), snapped by
argmax at execution.

> **Problem (action_expert): 4 points**
> ```bash
> VLA_IMPL=skeleton python -m pytest modules/15_vla/test_vla.py -k "flow or expert_block or sample_actions or round_trip"
> ```
> The time test checks the Beta mean (0.6, not 0.5) and replays the single `rand` draw. The
> block test changes a *masked* prefix key/value and requires the output not to move, changes a
> visible one and requires it to move, and checks that action tokens see each other. The loss
> test replays `ε` and `t` from the seed and hands an oracle velocity `ε − x₀`, for which the loss
> must be `< 1e-10` (and `> 1` for the flipped sign). The sampler test requires one Euler step with
> the straight-path velocity to land exactly on `x₀` from any noise.

**Notice: the flow head learns to *read* grounding fast and to *acquire* it slowly.** This is
the module's second result, and it took six runs to pin down. Trained from Module 2's VLM for
20,000 steps, the flow expert reached 1.00 on every position-shaped instruction and **stayed at
chance on colour for the whole run** (0.36–0.49 at every saved checkpoint), while the token model
trained on the same data for the same steps crossed to 0.94–1.00 (§5). The π0.5 recipe,
pre-training with discrete action tokens and post-training the flow head on top, is the fix:
with the ViT, merger and LM of the released token model and 6,000 steps for the expert (backbone
unfrozen), colour is at 0.91 after 1,000 steps, 0.99 from 4,000 and 1.00 / 0.96 at the end
(training / held-out templates), which is the released π0 checkpoint. Two controls sharpen the
reading. The same post-training on the *autoregressive* token backbone, the run that §5 shows
caught in the middle of its colour transition (0.94 / 0.72), ends at chance (0.45 / 0.52): a
binding that has just appeared does not survive six thousand steps of a new head pulling on
the LM. And the architectural variable we suspected, whether the expert gets a readout
position after the text (`<|action|>` in its prefix) or even the LM's final hidden state there
(`--readout-embed`, Octo's readout token feeding its head), changes nothing within noise: the
three variants on the parallel backbone are at 1.00 / 0.98, 1.00 / 0.98 and 0.99 / 0.98. The
hypothesis "the expert cannot see the last layer's computation in the per-layer keys and
values" was wrong, and it was one mask away from being wrong, which is the cheapest kind.

What is left is the gradient path. The token head puts the action loss directly on the
hidden state at the action position; the flow head reaches the LM only through the keys and
values of the prefix, with an MSE on noised action chunks that is dominated, at the high
noise levels `Beta(1.5, 1)` favours, by predicting the noise. Position-shaped instructions
survive this because they are learned in the first thousand steps regardless; the slow,
plateau-then-switch acquisition of attribute binding does not happen in 20,000 steps under
the weaker signal, though reading a binding the backbone already has takes a few hundred.
That is also a fair description of why π0.5 and FAST exist: Physical Intelligence reports
that discrete-token pre-training transfers language following to the flow policy better and
faster than flow matching from scratch. For your own systems the operational rule is the same
as §5's: train the cheap head first, confirm the capability by kind, then attach the expensive
head to a backbone that has finished learning.

The flow-time distribution is the one place Module 8 simplified π0 and this section does not;
swap `sample_flow_time` for `torch.rand` and you will measure how little it matters on five
discrete actions, and read π0's Appendix for why it matters at 50 continuous dimensions.

---

## §5 Training, and the one capability that arrives late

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
avoiding the 150 held-out pairs; 2.8M rows, so that in 20,000 steps of batch 256 no row is seen
twice. Four evaluation sets of 200 scenes on held-out layouts: *plain* (one square, training
templates), *paraphrase* (one square, held-out templates), *ambiguous* (two squares, training
templates), *ambiguous paraphrase* (two squares, held-out templates).

**Model and recipe.** The backbone is Module 2's released VLM, all of it: the 6-layer d=384 ViT
and the merger (14 M) and the 4-layer d=512 LM (22.7 M) that was fine-tuned on COCO captions,
with six new vocabulary rows. This is the OpenVLA / π0 starting point, a VLM that already
connects words to pixels. The token model trains in one stage with everything unfrozen: AdamW,
LM at 1e-4 and the rest at 3e-4, 200 warmup steps, cosine to 10%, bf16, clipping at 1.0, batch
256, 20,000 steps, parallel decoding; about 20 minutes alone on an H200. The π0 model is
**π0.5's two-stage recipe**: its ViT, merger and LM are the trained token model's (`--init-from`),
and the 4-layer, width-256 expert (4.4 M) is trained on top for 6,000 steps with the same
optimiser, backbone included. Why not the one-stage flow recipe is the subject of §4's Notice
and the ablation table below.

**The table.** Success within the budget on the four sets, 200 scenes each (a rate near 0.9
carries a standard error of about 0.02); the strict rate (`steps ≤ BFS + 2`), the wrong-square
rate and the per-kind breakdown are in `modules/15_vla/results.md`:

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

> **Problem (comparison): 2 points.** Reproduce the table within noise, and write three
> sentences: which cells test the vision encoder, which test the language, and which of the
> two heads you would choose for a discrete action space and why.

**Notice: the shortcut comes first; attribute binding arrives ten thousand steps later.** This
is the module's first result, and the first version of the recipe did not have it. Trained for
6,000 steps, the token model was at 1.00 on plain and paraphrase and at 0.82 on the ambiguous
set, and the breakdown by kind explained the 0.82 exactly: coordinates 1.00, quadrants 1.00,
**colour 0.46**, chance. The policy had learned "walk to the nearer square" (73% of its
wrong-square episodes ended on the nearer one) and every position-shaped instruction, and
ignored the colour word. It was not a data problem: a 400k-scene set (no row seen twice), a set
with *only* two-square colour scenes, a higher LM learning rate, initialising the LM from the
VLM instead of the base text model, and even dense supervision (the instruction as a question,
"row r column c" as a text answer, 2,000 steps) all stayed at chance on colour. It was not an
information problem either: a linear probe reads the colour of a square off its merged image
token with 100% accuracy at initialisation. Then one run was left to go for 20,000 steps
instead of 6,000, and colour went from chance at step 10,000 to 0.99 at step 15,000.

![success by instruction kind over training](results/grokking.png)

`grokking.png` plots success by instruction kind over the saved checkpoints of four runs.
Positions are learned within the first thousand steps in every run. Colour sits at chance for
between twelve and sixteen thousand steps and then switches on over two to three thousand:
the ViT-from-scratch token run crossed between steps 12k and 14k, the released-recipe
autoregressive run started at 16k and was at 0.94 when its schedule ended at 20k (that is the
0.98 / 0.91 row of the table: a run caught mid-transition), and the one-stage flow model never
crossed. The training loss shows the same event: the token runs sit on a plateau near 0.03
until the transition and then fall two orders of magnitude.

Why would this be hard? §1's Notice has the mechanism. A position-conditioned lookup ("the
square at row 3") is cheap under rotary embeddings; an attribute-conditioned lookup ("the
green square") requires the attention scores between a word's query and image tokens' keys to
align along a colour direction that nothing in the pretrained LM has ever had to use, and
until it aligns, the loss landscape is dominated by rows where the nearest-square shortcut is
right. The capability appears as a phase transition after a long plateau, the pattern Power et
al. (2022) named grokking, and its onset step varies by thousands between runs of the same
recipe. Three things to carry into your own training. *Report capabilities by kind*, not by
aggregate: 0.82 looked like "mostly works"; 0.46 on one kind said "does not work at all". *A loss
plateau at a small value is not convergence*: the plateau here was at 0.03, below what most
training logs would flag, and the loss had two more orders of magnitude to fall. And *the real
systems are not immune*: RT-2 and π0.5 co-train with web VQA and captioning data precisely so
that word-to-pixel binding is *inherited* rather than learned from robot data, and OpenVLA's
authors report that fine-tuning on robot data alone degrades it; Appendix B says how to add
that co-training here.

**Notice: the baselines are the table's calibration.** The vision-only model is the same
network trained with `--no-text`; it is perfect on plain scenes and at chance on ambiguous
ones, which is what proves the ambiguous sets measure language and not vision. The Module 8
behaviour-cloning policy is Module 8's released checkpoint run unchanged on these scenes with
the instructed square rendered as its goal image: it is the "instruction already resolved to a
position" upper bound, and it says that once grounding is done the control problem is solved
by a 2M-parameter CNN. The random policy at 0.01–0.03 is the floor. Without these three rows the
VLA rows would be unreadable.

---

## Try it: play a trained model

`bash scripts/download_checkpoints.sh vla` puts the two released models at
`data/vla/ckpt/openvla.pt` and `data/vla/ckpt/pi0.pt` (plus `vision_only.pt`, the baseline);
`play` defaults to them and runs on CPU in about a second per episode. `--layout N` seeds the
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
gif        : modules/15_vla/results/openvla_L7a_go_to_the_green_square.gif
```

![](results/openvla_L7a_go_to_the_green_square.gif)

Read the chunks against the path. Every chunk is a full four-step plan from the current frame
(`right right right up`), only its first action is executed, and the next frame produces a plan
that is the previous one shifted by one, which is what a consistent policy under
receding-horizon control looks like; the last chunks end in `stay`, the expert's parking
action. The purple square is two steps from the agent and the green one seven: a policy that
walks to the nearest square, which is what every model in §5 is before its colour transition,
turns up instead of right here.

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
gif        : modules/15_vla/results/pi0_L7a_go_to_the_green_square.gif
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
gif        : modules/15_vla/results/pi0_L12a_step_onto_the_orange_block.gif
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

---

## Appendix A: how this maps to the real systems

SAME = the real mechanism up to scale; SIMPLIFIED = the real mechanism with a named detail
dropped; DIVERGENT = a different mechanism, labelled at the point of use; OMITTED = a
load-bearing piece of the real system with no counterpart here.

| Component | Ours | Real system, and where it lives | Verdict |
|---|---|---|---|
| Environment and data (§1) | BlockWorld rendered at 112×112, 1–2 coloured squares; 400k BFS episodes; template instructions with held-out paraphrases | RT-2: 130k teleoperated episodes with language annotations; OpenVLA: Open X-Embodiment (970k episodes, 22 robots); π0: 10k hours of teleoperation; instructions are free-form annotations | SIMPLIFIED: a toy world with an exact oracle so that success is a fact, not a judgment; BFS experts instead of humans; templates instead of annotations |
| Observation (§1) | one 112×112 frame, 16 image tokens; optionally the previous frame too | OpenVLA: one 224×224 image, 256 tokens; π0: 2–3 cameras at 224×224 plus proprioceptive state; RT-2: one image | SIMPLIFIED (resolution, cameras); OMITTED: proprioception (the grid state is in the pixels) |
| Vision encoder and projector (§2) | Module 2's ViT (6 layers, d=384, 2-D RoPE) and 2×2 merger, from the released VLM | OpenVLA: DINOv2 + SigLIP features concatenated, 2-layer MLP projector (Prismatic); π0: PaliGemma's SigLIP-So400m with a linear projector; RT-2: PaLI-X's ViT-22B | SAME mechanism (pretrained encoder, learned projector, tokens into the LM); scale and the from-scratch Module 2 encoder are the differences (`modules/02_vlm/README.md` Appendix A) |
| Language model and init (§2, §5) | Module 2's 4-layer d=512 LM, already fine-tuned on captions; `--lm-init base` ablates to the text-only LM | OpenVLA: Llama-2 7B inside the Prismatic VLM; π0: Gemma 2B inside PaliGemma; RT-2: PaLI-X / PaLM-E | SAME: start from the complete VLM |
| Action vocabulary (§2) | 5 discrete actions as 5 new tokens plus `<|action|>`, appended after the vision tokens | RT-2: 256 bins per dimension written as text (PaLI-X: existing number tokens; PaLM-E: the 256 least frequent tokens overwritten); OpenVLA: the 256 least-used Llama tokens overwritten, 7 tokens per step | SIMPLIFIED: appended rather than overwritten (we own the tokenizer); actions are natively discrete so there is no binning |
| Action loss (§2) | next-token cross-entropy on the action tokens only | OpenVLA: "we only compute the loss on the action tokens" (Kim et al. 2024 §3); RT-2 likewise | SAME |
| Decoding (§2, §3) | greedy, constrained to the action tokens; `K` passes (`ar`) or one pass with placeholders (`parallel`) | RT-2 / OpenVLA: autoregressive greedy over the full vocabulary; OpenVLA-OFT: parallel decoding of empty action embeddings with bidirectional attention among them and an L1 regression head (Kim et al. 2025 §3.1) | SAME (ar); SIMPLIFIED (parallel: causal mask kept, token head instead of L1) |
| Chunking and execution (§3) | `K = 4`, execute 1 (receding horizon) or `K` (open loop); 1 or 2 frames | OpenVLA-OFT: K = 8 (LIBERO) / 25 (ALOHA), executed open loop; π0: 50-step chunks at 50 Hz; ACT: 100 with temporal ensembling; Diffusion Policy: predict 16, execute 8 | SAME mechanism; chunk lengths are a function of control frequency |
| Action expert (§4) | 4 layers of width 256, q/k/v projected to the LM's 16×32 attention width, one block per LM layer attending to that layer's prefix keys/values; prefix never sees actions; the prefix ends with the `<|action|>` readout token | π0: a 300M-parameter Gemma-shaped expert of width 1024 beside the 2B VLM; "mixture of experts" attention where action tokens attend to prefix keys/values at each layer with a blockwise mask (Black et al. 2024 §IV, openpi `models/gemma.py`); the prefix is image + language (+ the state token) | SAME; π0's prefix is bidirectional (PaliGemma) and ours is causal, as Module 2's is; `--no-readout` / `--readout-embed` are the variants of the §4 Notice (no measurable difference) |
| Action token inputs (§4) | `action_in(x_t)` concatenated with a sinusoidal time embedding → `Linear → SiLU → Linear`; positions continue the text counter | π0 `embed_suffix`: the same (openpi `models/pi0.py`); RoPE positions continue after the prefix | SAME |
| Flow matching (§4) | `x_t = t·ε + (1−t)·x₀`, target `ε − x₀`, `t ~ Beta(1.5, 1)` scaled to `[0.001, 1)`, 10 Euler steps | π0: identical (Black et al. 2024 §IV, Appendix B) | SAME |
| Action space of the flow head (§4) | centred one-hot in `{−1, +1}^5` per step, argmax at execution | π0: continuous joint targets normalised to `[−1, 1]`, 18 dimensions with zero padding | SIMPLIFIED: the relaxation exists because our actions are discrete (Module 8 §5 explains the cost) |
| Recipe (§5) | tokens: one stage, everything trains, 20k steps, AdamW 3e-4 / 1e-4; π0: the token model's ViT, merger and LM, then 6k steps of flow post-training with everything training | OpenVLA: full fine-tuning of the VLM for 27 epochs on 64 A100s, then LoRA per robot; π0: pre-training on the cross-embodiment mixture, then post-training per task; **π0.5: pre-training with discrete FAST action tokens, then flow-matching post-training** (Intelligence et al. 2025 §IV); RT-2: co-fine-tuning with the original web mixture | SAME for π0.5's two stages (ours uses the 5 native tokens where π0.5 uses FAST's DCT tokens); SIMPLIFIED (scale); OMITTED: web-data co-training (the §5 Notice says what it would buy) |
| Evaluation (§3, §5) | success within `max(4, ⌈2 × BFS⌉)`, strict `≤ BFS + 2`, wrong-square rate; held-out layouts, held-out paraphrases, two-square scenes; 200 scenes per cell | success rate over real-robot trials (tens per task); LIBERO / SIMPLER simulators for OpenVLA-OFT; language-following probes in RT-2 ("emergent" evaluations) and π0.5 | SIMPLIFIED: the protocol is the robot one, the oracle is ours |

Where to read next, by section:

| Section | Where to read next |
|---|---|
| §2 | Brohan et al. 2023 (RT-2), §3 on action tokens and co-fine-tuning; Kim et al. 2024 (OpenVLA), §3 on the action tokenizer and the loss |
| §3 | Kim et al. 2025 (OpenVLA-OFT) on parallel decoding, chunking and the L1 head; Zhao et al. 2023 (ACT) on why chunks |
| §4 | Black et al. 2024 (π0) §IV and Appendix B; the openpi code for the attention layout; Intelligence et al. 2025 (π0.5) for co-training and discrete-token pre-training; Ghosh et al. 2024 (Octo) for the readout token; Pertsch et al. 2025 (FAST) for why tokens train faster than flow |
| §5 | Power et al. 2022 (grokking); Liu et al. 2023 on the mechanics of delayed generalisation; the RT-2 "emergent capabilities" evaluations for what web co-training buys |

## Appendix B: what is left out, and the first extensions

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
  where the flow expert's advantage over tokens lives (Black et al. 2024 §V).
- **OFT's L1 head and bidirectional action attention.** Parallel decoding is here; the
  regression head and lifting the causal mask among the action slots are each a few lines.
- **Proprioception and multiple cameras.** π0 feeds the joint state as a token and two or
  three images; `history=2` is the two-image path, a state token is one embedding.
- **Serve it with Module 1.** Autoregressive chunk decoding wants a KV cache; the engine's
  prefill-with-image-embeddings extension from Module 2's Appendix B applies unchanged.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 scenes_and_language | 3 |
| §2 action_tokens | 4 |
| §3 chunking_protocol | 3 |
| §4 action_expert | 4 |
| §5 comparison | 2 |
| **Total** | **16** |
