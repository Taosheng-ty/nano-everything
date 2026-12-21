# Module 16: Quantization — Serving the Base Model in 8 and 4 Bits

*Part of [nano-everything](../../README.md), module 16. Prerequisite: the base
Transformer in `nano_everything/core/modules.py` (adapted from Stanford CS336 Assignment 1).*

The base model is stored as 32-bit floats. This handout shrinks it to 8 and then 4 bits per
weight with the formats and methods that are actually deployed in 2024–2026: FP8 weights and
activations (vLLM's and TensorRT-LLM's serving default), weight-only int4 with GPTQ and AWQ
(what the Hub's `-GPTQ` / `-AWQ` checkpoints are), int8 W8A8 with SmoothQuant, the
block-scaled 4-bit floats MXFP4 (gpt-oss) and NVFP4 (Blackwell), an int8 / fp8 KV cache, and
NF4 as the storage format of QLoRA. It closes part of the remaining 4-bit gap with a short
quantization-aware fine-tune, writes the Triton kernel that reads 4-bit weights inside the
decode matmul, and measures what each step costs in validation loss, bytes and tokens per
second, on two models of different scale. Everything is post-training: the whole module needs
well under one GPU-hour.

---

## 0. Why a researcher should build this

Every model you download in 2025 comes in `FP8`, `GPTQ-Int4`, `AWQ`, `MXFP4`, `NVFP4`, `NF4`
or `Q4_K_M` form, and every serving engine has a `--quantization` flag. The ideas behind those
flags are small and each one leaks into research:

| Quantization idea | Where it shows up in your experiments |
|---|---|
| Group-wise scales, asymmetric grids | why 4-bit models have "4.5 bits per weight"; what `g128` in a model name means |
| GPTQ's Hessian compensation | why a calibration set matters, and what it can and cannot fix |
| AWQ's activation-aware scaling | why "which weights matter" is a property of the activations, not the weights |
| FP8 W8A8 | why a floating grid makes activation quantization trivial, and why FP8 lost to int8 on *weights* |
| SmoothQuant and int8 W8A8 | activation outliers; why per-tensor int8 activations fail and per-token works |
| MXFP4 / NVFP4 block-scaled floats | what "4-bit" means on Blackwell; why a power-of-two block scale costs quality and an e4m3 one does not |
| KV-cache quantization | where the trainer-vs-inference logprob mismatch of an RL loop can come from |
| QAT with a straight-through estimator | why a few hundred fine-tuning steps recover what PTQ lost, and why not all of it |
| W4A16 GEMV kernels | why decode is memory-bound and weight bytes, not FLOPs, set the token rate |
| Greedy agreement vs validation loss | why a 0.02-nat loss change can flip most greedy continuations, and what that does and does not mean |

The deliverable is a *table*: (format, method) × (val loss, Δ, bytes, tok/s, agreement) for
the 22.7M-parameter TinyStories model and the 45M-parameter OpenWebText model, with every
number produced by code you wrote and tested.

**The recommended path.** §1–§6 and §11 are the core (formats, RTN, GPTQ, AWQ, FP8 W8A8,
SmoothQuant, evaluation). §7 (MXFP4 / NVFP4) is a short measurement on top of §1. §8 (KV
cache) reuses Module 1's FP8 pool and is short. §9 (QAT) and §10 (the kernel) are each one
idea; do §10 if you did Module 1's kernels.

**What you will not build.** Mixed-precision search per layer, llama.cpp's k-quant
super-blocks, FP8 *training*, 2-bit and codebook methods (QuIP#, AQLM), 3-bit formats (not
deployed anywhere that matters), or a serving integration beyond what Module 1's engine
already gives for free (it runs the quantized model as is, §11). Appendix A says what each
real system does instead.

---

## 1. Setup

```
nano_everything/quant/skeleton.py    ← you implement this (docstrings are the spec)
nano_everything/quant/reference.py   ← full solution; peek only after a section passes
nano_everything/quant/train.py       ← quantize / eval / kv / qat / bench / outliers / report / play
modules/16_quant/make_skeleton.py    ← regenerates the skeleton from the reference
modules/16_quant/make_showcase.py    ← the scored showcase gallery
modules/16_quant/test_quant.py               ← the grader, one group per section
modules/16_quant/README.md            ← this handout
modules/16_quant/results.md             ← numbers and figures from the reference runs
```

Select the implementation with an environment variable:

```bash
QUANT_IMPL=skeleton  python -m pytest modules/16_quant/test_quant.py -k formats      # your code
QUANT_IMPL=reference python -m pytest modules/16_quant/test_quant.py                 # sanity check the grader
```

The model always comes from `nano_everything.core.modules` and is never edited: quantization swaps its
`Linear` and `Embedding` sub-modules for quantized ones from the outside. Tests run on CPU in
about five seconds; the §10 kernel tests need a GPU and skip otherwise (the §5 FP8 GEMM test
checks `torch._scaled_mm` against its emulation when a GPU is present). The tiny test model is
vocab 97, context 64, d_model 32, 2 layers, 4 heads.

**What you get for free.** `QuantFormat` / `parse_format` (format names), the `QTensor`
container, `QuantLinear` / `QuantEmbedding` / `FP8Linear` / `W8A8Linear` shells, the
block-by-block driver `quantize_model`, checkpoint I/O (`save_quantized` / `load_quantized`),
the `Calibrator` context manager and the evaluation helpers. You write the numerics: §1 the
grids (including the e2m1 block-scaled ones), §2 RTN, §3 GPTQ, §4 AWQ, §5 FP8 activations and
the FP8 Linear, §6 SmoothQuant and int8 activation quantization, §8 KV quantization, §9 the
straight-through estimator, §10 the kernel.

**Workflow.** Read the section, read the docstrings of the functions it names in
`quant/skeleton.py`, implement, run the `-k` filter, repeat. Each section ends with a *Notice*:
the researcher's takeaway.

**Byte accounting used throughout.** The TinyStories model has 22.7M parameters: 12.6M in the
four Transformer blocks, 5.1M in the embeddings and 5.1M in `lm_head`. In fp16 that is 45.4 MB.
"Block weights" below means the attention and FFN matrices, the part the main weight format
applies to; embeddings and `lm_head` are quantized to int8 in every released model (per-row for
the lookup table, with the same method as the blocks for the head), which is what llama.cpp's
`Q4_K_M` does for `output.weight` and roughly what GPTQ and AWQ releases do when they do not
leave the head in fp16. A 4-bit group-wise weight costs `4 + 32/g + 8/g` bits (code, fp32 scale,
uint8 zero point): 4.31 bits at `g128`, 5.25 at `g32`; MXFP4 is 4.25 (an 8-bit scale per 32)
and NVFP4 4.5 (an 8-bit scale per 16) in their native layouts, which is what the bytes column
counts for them.

---

## §1 Number formats

**Background.** A quantized weight is a small integer `u` plus a few floats that turn it back
into a real number: `w ≈ (u − z) · s`. The **scale** `s` and **zero point** `z` are shared by a
group of weights; the choice of group is the whole design space. *Per-tensor*: one `(s, z)` for
the matrix. *Per-channel*: one per output row (every weight that feeds one output unit).
*Group-wise*: one per `g` consecutive input columns of a row, `g = 32 … 128`, the choice of
every modern 4-bit format (GPTQ `g128`, AWQ `g128`, llama.cpp `Q4_0` has `g32`). Smaller groups
track local magnitude better and cost more bits for scales. **Symmetric** grids fix
`z = 2^(b−1)` and set `s = max|w| / (2^(b−1) − 1)`; **asymmetric** grids use the min–max range
with an integer zero point, so a one-sided group does not waste half its levels. At 8 bits
nobody bothers (symmetric); at 4 bits everybody uses asymmetric (GPTQ `sym=False`, AWQ,
`Q4_1`/`Q4_K`). Three floating-point grids matter too. **fp8** (`e4m3` with 3 mantissa bits,
range ±448; `e5m2` with 2 and a wider range) has a *relative* error that is the same at every
magnitude, so it needs only a coarse per-tensor or per-channel scale and no zero point; it is
the format of §5 and of the KV cache in §8. **e2m1** (4 bits: sign, 2 exponent bits, 1 mantissa
bit; magnitudes `{0, ½, 1, 1½, 2, 3, 4, 6}`) is the element of the two **block-scaled** formats
that Blackwell tensor cores read natively: **MXFP4** (OCP Microscaling, 2023) shares one
`e8m0` scale, a pure power of two, per block of 32, and **NVFP4** (NVIDIA, 2025) shares one
`e4m3` scale per block of 16 under a per-tensor fp32 scale. Their codes are nibbles like
int4's; what differs is the grid (8 magnitudes instead of 16 levels, denser near zero) and the
scale (8 bits, applied inside the matrix-multiply instruction). §7 measures them. **NF4**
(bitsandbytes, the QLoRA paper) places its 16 levels at the quantiles of a Gaussian, because
trained weights are close to Gaussian within a block; it is the storage format QLoRA
fine-tunes on top of (§9).

**Spec.** `QuantFormat(kind, bits, group_size, symmetric)` and `parse_format("int4-g128")` are
given. Implement `quant_params(w, fmt) → (scale, zero)` of shape `(R, G)` (`R = N` rows, or 1
for per-tensor; `G` groups, the last one possibly shorter): `amax / qmax` or the min–max grid
for ints, `amax / 448` for fp8, `amax` for NF4, `2^(⌊log₂ amax⌋ − 2)` for MXFP4 (an e8m0 value;
`2` is the exponent of e2m1's largest magnitude 6), and for NVFP4 the two-level
`e4m3(amax / 6 / s_tensor) · s_tensor` with `s_tensor = tensor_amax / (448 · 6)` (the block
scale must be representable in 8 bits; the `tensor_amax` argument lets GPTQ use the original
matrix's maximum). `encode(w, scale, zero, fmt)` to integer codes (int32), fp8 values, NF4
grid indices, or e2m1 codes (`sign << 3 | index` of the nearest magnitude in `E2M1_GRID`,
saturating at 6, exact ties to the even index as hardware RNE does), `decode(codes, scale,
zero, fmt)` back to floats, `pack_4bit` / `unpack_4bit` (two codes per byte, even column low
nibble), `quantize_tensor` (params → encode → pack into a `QTensor`) and `fake_quant` (the
dequantized weight the model will see). Scales must stay strictly positive.

> **Problem (formats): 3 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k formats
> ```
> The round-trip test checks that every weight lands on its nearest grid point (error at
> most half a step), that re-quantizing a dequantized tensor is a fixed point, that a
> positive-only group uses all 16 asymmetric levels while the symmetric grid leaves half of
> them empty, that the 80-column case gets a third, 16-wide group, that fp8 error follows the
> mantissa (2⁻⁴ relative for e4m3, 2⁻³ for e5m2), that NF4 beats symmetric int4 on Gaussian
> weights, and (`test_formats_e2m1_block_scaled_mxfp4_and_nvfp4`) that a block whose maximum
> is `6 · 2^k` reproduces the e2m1 grid exactly at MXFP4 scale `2^k`, that the eight midpoints
> round to even, that every MX scale is a power of two with `amax / scale ∈ [4, 8)`, that every
> NVFP4 block scale is an e4m3 value times the tensor scale, and that NVFP4's error is below
> MXFP4's on Gaussian weights.

**Notice.** The bit count in a model's name is not the bit count on disk. `int4-g128`
asymmetric with an fp32 scale and a uint8 zero costs 4.31 bits per weight; `g32` costs 5.25;
MXFP4 4.25 and NVFP4 4.5 are the *cheapest* 4-bit formats per weight because their scales are
8-bit floats, and the e4m3 block scale of NVFP4 is itself the "double quantization" idea of
QLoRA (scales quantized to 8 bits) done in hardware. llama.cpp's `Q4_K` puts a 6-bit sub-scale
per 32 weights under an fp16 super-scale per 256 to land at 4.5. When two papers both say
"4-bit" and disagree by 0.3 nats, check the group size first; it is usually the larger of the
two differences between them.

---

## §2 Round-to-nearest and the quantized model

**Background.** The simplest post-training quantization (PTQ) is to apply §1 to every weight
matrix independently: **round-to-nearest (RTN)**. It needs no data and takes a second. It is
also the baseline every method below must beat, and at 8 bits it is all you need. A weight-only
quantized Linear stores the codes and scales and, in the simplest implementation, dequantizes
them back to fp16 for every matmul; a kernel that skips the materialised fp16 weight is §10.

**Spec.** `quantize_linear_rtn(lin, fmt)` returns a `QuantLinear` holding
`quantize_tensor(lin.weight, fmt)`. `QuantLinear.forward` is given: `F.linear(x,
dequantize(W))` on CPU, the §10 kernel on CUDA when enabled. `quantize_model(model, recipe,
calib_ids)` (given) walks the blocks and `lm_head`, replaces each Linear using the recipe's
method, and turns the embedding into an int8 `QuantEmbedding`; `save_quantized` /
`load_quantized` write and rebuild the packed model; `model_bytes` and `block_linear_bytes`
count what is stored.

> **Problem (rtn): 2 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k rtn
> ```
> `test_rtn_int16_model_is_near_exact_and_int4_shrinks_bytes` quantizes the tiny model to 16
> bits (logits within 2e-3 of the original) and to `int4-g32` (block weights under 40% of
> fp16, whole model under 55%); the round-trip test saves a GPTQ model and reloads it to
> identical logits.

**Notice.** The int8 row of §11's table is the one every practitioner should memorise: at 8
bits, *round-to-nearest per channel is lossless* (Δ val loss +0.0002 on both models here) and
nothing fancier is worth its calibration run. The entire PTQ literature is about 4 bits and
below, where the step size is 16× larger and the error per weight is no longer small compared
with the weight itself. Keep this in mind when a paper reports int8 gains from a complicated
method: the baseline was mis-set.

---

## §3 GPTQ: compensate the rounding error with the Hessian

**Background.** RTN rounds each weight on its own. But a layer's job is to produce `X Wᵀ` for
the inputs `X` it actually sees, and the error that matters is `‖X Wᵀ − X Ŵᵀ‖²`, whose
Hessian with respect to one row of `W` is `H = 2 Xᵀ X / n`, the same for every row. Optimal
Brain Quantization (Frantar & Alistarh 2022) quantizes one weight at a time and updates all
remaining weights of the row to cancel the error through `H⁻¹`; GPTQ (Frantar et al. 2022)
made that run on billion-parameter matrices with three tricks: quantize *columns* in a fixed
order for all rows at once (so the per-row `H⁻¹` updates become one matrix operation), batch
the updates lazily in blocks of 128 columns, and read the needed entries of `H⁻¹` from the
upper Cholesky factor of `H⁻¹`, which is numerically stable where the explicit inverse is not.
A damping term `λ = 0.01 · mean(diag H)` on the diagonal handles near-singular Hessians; dead
inputs (never active) get `H_ii = 1` and `W_:i = 0`.

**Spec.** `Calibrator._hook` accumulates, per hooked Linear, the running `H = 2/n Σ x xᵀ` of its
inputs (plus `max|x|` and `mean|x|` per channel and a random sample of input rows for §4 and
§6). `gptq_quantize(W, H, fmt, blocksize=128, percdamp=0.01)` implements Algorithm 1 as spelled
out in its docstring, computing each scale group's parameters from the *error-compensated*
columns when the column loop reaches the group's first column, and returns a `QTensor`.
`layer_output_error(X, W, Wq)` is the quantity being minimised.

> **Problem (gptq): 4 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k gptq
> ```
> At 16 bits GPTQ must reproduce the original weight (its compensation steps are then
> vanishingly small). At `int4-g32`, `int4-g16-sym`, `nvfp4` and `int8` the layer output
> error must be below RTN's, both on the calibration inputs and on a fresh sample from the
> same distribution, which is the point of carrying `H` rather than the data (the `nvfp4` case
> shows the algorithm is grid-agnostic). The last test trains the tiny model for 60 steps so it
> has structure, then checks that the GPTQ `int4-g16` model beats the RTN one on held-out loss.

**Notice.** GPTQ never changes the grid, only which grid point each weight lands on. Its
compensation is exact for the calibration *distribution* and only that, so the calibration set
is a hyperparameter: GPTQ-for-LLaMA used 128 random C4 windows, and the reference run uses 128
random 256-token training windows (`--n-calib`). On TinyStories at `int4-g128` GPTQ cuts the
loss penalty from +0.030 (RTN) to +0.017; on MXFP4, whose power-of-two scales round worst,
from +0.039 to +0.025. The gain grows with the error it is cancelling. Also notice what it cannot fix: a
weight whose group has one outlier gets a coarse scale no matter how the others are rounded.
That is §4's job.

---

## §4 AWQ: scale the salient channels before rounding

**Background.** Lin et al. (2023) observed that a small fraction of weight *input channels*
(about 1%) carry most of a layer's output error, and that which channels these are is decided
by the **activations**, not the weights: a channel whose inputs are large magnifies its weights'
rounding error. Keeping those channels in fp16 works but is unfriendly to kernels. AWQ's trick
is mathematically free: scale input channel `j` of `W` by `s_j > 1` and the corresponding input
by `1/s_j`. The product is unchanged; the quantization error of the salient columns shrinks
because the scale of their group is now dominated by them. The `1/s_j` is folded into the
previous operation (the RMSNorm gain, or the output rows of the Linear that produced the
input), so inference costs nothing. The scale is `s = (mean|x|)^α`, normalised, with `α` found
by a grid search over `[0, 1]` that minimises the layer's output error on calibration inputs;
the paper's `α` is per-block, ours is per scale group.

**Spec.** `scale_groups(model, layer)` (given) lists the four groups of a block, each with the
Linears that share an input and the op before them: `ln1 → {q, k, v}`, `v_proj →
output_proj` (attention is linear in V), `ln2 → {w1, w3}`, `w3 → w2` (the SwiGLU product is
linear in the `w3` branch). `fold_scales(group, s)` multiplies the input columns of every
Linear in the group by `s` and divides the previous op's output by `s`; the network function
must not change. `awq_search_scale(group, stats, fmt, n_grid=20)` tries `α ∈ {0, 1/20, …, 1}`,
`s = mean|x|^α / √(max s · min s)`, scores `Σ ‖X Wᵀ − (X/s) fake_quant(W·s)ᵀ‖²` over the group's
Linears on the sampled inputs, and returns the best `s` and `α`. `α = 0` is RTN, so the search
cannot lose on the calibration sample.

> **Problem (awq): 3 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k awq
> ```
> `test_awq_fold_scales_leaves_the_network_function_unchanged` folds random scales into all
> four groups of both blocks and the head and demands identical logits to 1e-4. The search
> test plants four input channels 30× larger than the rest and checks that `α > 0`, that the
> output error drops below RTN's, and that the four largest `s` are exactly those channels.

**Notice.** Two things. First, AWQ beats RTN on both models but loses to GPTQ at every bit
width here (`int4-g128`: +0.027 vs +0.017 on TinyStories; +0.027 vs +0.019 on OpenWebText).
That is the expected order for a small model with mild outliers: AWQ's advantage in the paper
comes from models whose activation outliers are extreme and from pairing the scaling with
grid-searched *clipping* of the weight range, which this module leaves out (Appendix B). The
two are also composable: scale with AWQ, then round with GPTQ. Second, look at the `α` values
the search picked, printed by `quantize`: around 0.1–0.3 for the attention inputs and up to
0.6 for `w2`, whose input (the SwiGLU product) has the heaviest tails. `α` is a measurement of
how outlier-heavy a layer's input is, and the same number reappears in §6 as SmoothQuant's
migration strength.

---

## §5 FP8 W8A8: the serving default

**Background.** Hopper and Ada tensor cores multiply `e4m3` by `e4m3` at twice the fp16 rate
with fp32 accumulation, and `e4m3` keeps 3 mantissa bits at every magnitude: its rounding
error is *relative* (at most 2⁻⁴ of each value), not a fixed step. That one property
dissolves the activation problem §6 spends a section on. An outlier channel 50× larger than
the rest costs the small channels nothing, because every value is rounded against its own
exponent. So FP8 W8A8 needs no calibration, no smoothing and no zero points: `amax / 448` per
output channel (or per tensor) for the weights, computed once; `amax / 448` per token for the
activations, computed on the fly; one GEMM that takes both scale vectors. This is what vLLM
does with `--quantization fp8` on Hopper, what TensorRT-LLM's FP8 recipe does, and what the
`-FP8` checkpoints on the Hub (Llama-3.1-405B-FP8, DeepSeek-V3's released weights) contain:
`e4m3` weights plus scales. Against int8 W8A8 the weights are no smaller and the GEMM no
faster; what you buy is that it works out of the box. What you pay is visible on the
*weights*: at 8 bits, an integer grid has 7 bits of precision at the group's maximum while
`e4m3` has 3 bits everywhere, so fp8 weight-only (§1) loses to int8 per-channel (+0.0017
vs +0.0002 nats on TinyStories). Integers win on weights, floats win on activations, which is
why the modern recipe is fp8 for W8A8 serving and int4 (with a float block scale, §7) for
weight-only.

**Spec.** `quantize_activations_fp8(x, per_token)` returns `e4m3` codes and the fp32 scale
(one per row, or one for the tensor). `FP8Linear(weight, weight_scale, act_quant)` (shell
given) stores `e4m3` weights and per-channel or per-tensor scales; implement its `forward`:
quantize the incoming activations dynamically and call `fp8_matmul` (given:
`torch._scaled_mm` with row-wise scales on CUDA when `K` and `N` are multiples of 16, fp32
emulation of the same arithmetic otherwise), returning the input dtype. `quantize_model(
method="fp8")` swaps every Linear with no calibration pass; `weight_scale="per_tensor",
act_quant="per_tensor"` is the all-static-shaped variant that int8 cannot afford.

> **Problem (fp8): 2 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k fp8_w8a8
> ```
> `test_fp8_w8a8_activations_survive_outliers_without_smoothing` builds the §6 inputs (two
> channels 50× larger than the rest) and demands that, under one per-tensor scale, the error
> on the 62 ordinary channels is below a tenth of int8's, and that per-token `e4m3` error is
> within half an ulp of the 3-bit mantissa. The Linear test checks the module against the
> emulated math, against `torch._scaled_mm` when a GPU is present, and bounds the
> total-variation distance of the FP8 W8A8 model's next-token distributions with no
> calibration at all.

**Notice.** Read the W8A8 rows of §11's table side by side (TinyStories). Per-tensor int8
activations without smoothing: **+0.34** nats. Per-tensor `e4m3` weights *and* activations,
without smoothing: **+0.0054**. Per-token `e4m3`: **+0.0045**, against +0.0017 for fp8
weights alone, so quantizing every activation to 3 mantissa bits costs about 0.003 nats, a
sixth of int4-g128 GPTQ's gap and a hundredth of what the same granularity costs int8. That
is the entire reason the industry moved: SmoothQuant is a repair for a grid that cannot
represent outliers, and a floating grid does not need the repair. The cost shows up in
agreement rather than loss: a third of the greedy continuations stay identical to fp16 (0.34)
against 0.78 for int8 weight-only and 0.53 for smoothed int8 W8A8, because the activation
rounding perturbs every logit a little, and §11 (d) explains why greedy decoding amplifies
that. Per-tensor is as good as per-token here, which is what makes *static* FP8 activation
scales (TensorRT-LLM's choice; one calibration pass for `amax`) viable where static int8
never was. DeepSeek-V3
went one step further and *trained* in `e4m3` with 1×128 activation tiles and 128×128 weight
blocks (Appendix A); that is the same format with finer scale granularity, chosen so that
one block's outlier cannot flatten a whole row.

---

## §6 SmoothQuant and int8 W8A8: quantizing the activations too

**Background.** Int8 tensor cores exist on every GPU since Turing, including the Ampere
fleet that has no fp8; **int8 W8A8** is what runs there, and it is the format where the
activation problem is sharpest. Weights are easy (§2). Activations are not:
LLM activations have a few **outlier channels** 10–100× larger than the rest (Dettmers et al.
2022, LLM.int8), and they must be quantized *on the fly*, so there is no time for GPTQ. A
single scale for the whole activation tensor (per-tensor) lets the outliers set the step and
crushes everything else; a scale per token (per-token dynamic) helps, but the outlier
channels are the same in every token, so it only partly helps. SmoothQuant (Xiao et al. 2022)
uses the same identity as AWQ in the other direction: divide activation channel `j` by
`s_j = max|x_j|^α / max|W_:j|^(1−α)` and multiply the weight column by `s_j`, with `α = 0.5`
splitting the difficulty evenly. The outliers migrate from the activations, where they are
hard, into the weights, where they are easy. The `1/s` is folded into the previous op exactly
as in §4.

**Spec.** `smooth_scale(act_absmax, weights, alpha)` is the formula with the weight maximum
taken over every Linear sharing the input. `quantize_activations_int8(x, per_token)` returns
symmetric int8 codes and a scale per row (or one scale for the tensor). `W8A8Linear.forward`
quantizes the incoming activations dynamically, multiplies int8 by int8 with exact int32
accumulation (`int8_matmul`, given: `torch._int_mm` on CUDA, float64 emulation elsewhere) and
rescales by `s_x · s_w`. The `"smooth"` method of `quantize_model` folds the scales per group
and swaps in `W8A8Linear`; `act_quant="per_tensor"` and `smooth_alpha=0` give the ablations.

> **Problem (smoothquant): 3 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k smoothquant
> ```
> `test_smoothquant_per_tensor_activation_quant_fails_on_outliers_and_smoothing_rescues_it`
> builds inputs with two channels 50× larger than the rest: per-tensor int8 error must be more
> than 3× per-token's, and after smoothing the per-tensor W8A8 output error must fall below a
> fifth of the unsmoothed one. The model-level test bounds the total-variation distance of
> the W8A8 next-token distributions from the fp model.

**Notice.** The ablation in §11's table is the whole argument in three rows. TinyStories,
val loss: per-tensor activations without smoothing **+0.341**; per-tensor with smoothing
+0.029; per-token with smoothing **+0.0015**. OpenWebText: +0.330, +0.037, +0.0017. Per-tensor
static activation scales are what int8 tensor-core kernels want (one multiply at the end), and
without smoothing they are unusable; with smoothing they are a 4-bit-weight-sized loss; and
per-token dynamic scaling, which costs an `amax` per row inside the kernel, makes W8A8 nearly
free. That is why SmoothQuant's `α` is a required ingredient of every *int8* W8A8 deployment
and why FP8 W8A8 (§5), whose floating-point grid does not care about outliers, has replaced
it wherever the hardware supports it (Appendix A). `modules/16_quant/results/activation_outliers_tinystories.png`
shows the per-channel maxima before and after smoothing. On these small models the outliers
are mild (the largest channel is 4× the median on TinyStories, 11× on OpenWebText, against the
60-100× of a 7B model) and smoothing moves them only partway (to 3-4× and 8×); the per-tensor
rows still lose a third of a nat without it, which is the point: one int8 grid per tensor has
no room for *any* channel that is several times the typical one.

---

## §7 Block-scaled 4-bit floats: MXFP4 and NVFP4

**Background.** The 4-bit formats of 2025 are floating point. OpenAI shipped gpt-oss-120b and
-20b (August 2025) with their MoE weights in **MXFP4**, and NVIDIA's Blackwell tensor cores
read **MXFP4** and **NVFP4** natively at twice the fp8 rate. The element is `e2m1` (§1): eight
magnitudes `{0, ½, 1, 1½, 2, 3, 4, 6}` and a sign, so 15 distinct values against int4's 16, but
spaced like a Gaussian's quantiles (dense near zero, sparse at the tails), the same argument as
NF4 made in hardware. The scale is the difference between the two. MXFP4 (OCP Microscaling
spec) shares one **e8m0** scale, a pure power of two, per block of 32: free to apply (an
exponent add) but it cannot place the block's maximum at 6; `amax / scale` lands anywhere in
`[4, 8)`, so a block whose maximum falls in `(6, 8) · scale` saturates its top values and a
block at `4 · scale` uses only two thirds of the grid. NVFP4 shares one **e4m3** scale per block
of 16 under a per-tensor fp32 scale: the block maximum maps to 6 exactly (up to e4m3's 3 bits),
and the half-size block tracks local magnitude twice as closely, for 0.25 bit more per weight.
Both put the scale into the matrix-multiply instruction's operands, so dequantization costs
nothing, which is what a group-wise int4 needs a Marlin-class kernel (§10) to approximate.
This GPU is Hopper and runs neither; the module simulates both bit-faithfully (quantize,
then dequantize to fp16) to measure *quality*. The speed claim needs Blackwell.

**Spec.** Everything is in §1: `parse_format("mxfp4")` / `("nvfp4")` (given; fixed blocks of
32 and 16), `quant_params` (the e8m0 and two-level e4m3 scales), `encode` / `decode` (e2m1
codes). Because the formats live behind `QuantFormat`, RTN, GPTQ (`tensor_amax` from the
original matrix), the checkpoint format, `play` and the engine all work unchanged; the sweep
runs both with RTN and GPTQ. Nothing new to implement; the problem is the measurement.

> **Problem (mx): part of §1's tests and of §11's experiments**
>
> `-k mxfp4` runs the e2m1 test; the §11 sweep produces the four MX / NV rows and paragraph
> (e) of the write-up compares them with `int4-g32`, `int4-g128` and fp8.

**Notice.** §11 (e) has the numbers; the shape of the result is the lesson. MXFP4 with plain
rounding is the *worst* 4-bit row in the table (+0.039 on TinyStories, against +0.030 for
int4-g128 RTN at the same bytes) and NVFP4 with GPTQ one of the best (+0.016, beating
int4-g128 GPTQ with the highest agreement of any 4-bit format), and the two formats differ
only in the block size and in eight bits of scale encoding. A power-of-two scale cannot put
the block's maximum on the grid's top value, so part of every block is either saturated or
wasted; an e4m3 scale can, to 3 bits. That is the whole of NVFP4's design, and it is why
OpenAI's MXFP4 release leans on its training-time pipeline where NVIDIA's NVFP4 recipe gets
away with a calibration pass. When a new hardware format arrives, ask two questions before
reading its benchmark table: what is the scale's encoding, and was the number produced with
RTN or with a compensating method. The second question is why GPTQ is still in every
quantization toolkit three years on.

---

## §8 KV-cache quantization

**Background.** At long context and large batch the KV cache, not the weights, fills the GPU
(Module 1, §2). Quantizing it is a different problem from quantizing weights: K and V are
*activations*, written once per token and read at every later step, so the scheme must be
online and cheap. The standard choice is one scale per (token, head) over the `d_head`
dimension, in int8 or fp8; vLLM's `--kv-cache-dtype fp8` uses a static per-layer scale
instead. KIVI (Liu et al. 2024) showed that K should be quantized per *channel* and V per
token at 2 bits because K's outliers live in fixed channels. Module 1's `KVPool` already
implements the fp8 per-(token, head) scheme; this section measures what it and its int8 / int4
siblings cost, by position in the context.

**Spec.** `quantize_kv(x, fmt)` on `(…, H, d)` returns codes and a scale per `(…, head)`:
`amax / 127` for int8, `amax / 7` for int4, `amax / 448` for fp8 e4m3 (bit-identical to
`engine_reference.KVPool._quantize`; the test imports it). `forward_with_kv_quant(model,
ids, kv_fmt, k_fmt=None)` re-implements the base forward over the model's sub-modules (the
way the engine does) and passes K (after RoPE, as engines cache it) and V through
quantize → dequantize before attention; with `kv_fmt=None` it equals `model(ids)`.

> **Problem (kv_cache): 2 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k kv
> ```

**Notice.** TinyStories, val loss: fp16 KV 1.2747; int8 1.2748; fp8 e4m3 1.2759; fp8 e5m2
1.2798; int4 1.2998. Keys matter more than values: int4 on K alone costs +0.021, on V alone
+0.004 (`modules/16_quant/results.md`), which is KIVI's observation and the reason K gets the finer
treatment in every mixed scheme. The error is *not* larger at late positions
(`kv_loss_by_position_tinystories.png`): a quantized cache perturbs every key by the same
relative amount, and attention over more keys averages it out as much as it compounds it.
For the RL practitioner the number to carry is the fp8 one: +0.0012 nats is the size of the
logprob mismatch you introduce between an fp16 trainer and an fp8-KV inference engine before
any kernel or batching difference, and it is the same per-token, per-head scheme Module 1's
§11 test bounds in total-variation distance.

---

## §9 Quantization-aware training (short)

**Background.** PTQ leaves a gap (+0.017 at `int4-g128` with GPTQ). QAT closes part of it by
training *through* the quantizer: the forward pass uses the quantized weight `fake_quant(w)`,
the backward pass pretends the rounding was the identity, the **straight-through estimator**
(Bengio et al. 2013; Jacob et al. 2018 for int8 CNNs; LLM-QAT for LLMs). In code that is one
line: `w + (fake_quant(w) − w).detach()`. The scale is recomputed from the current weights
every step, so weights can migrate across grid boundaries. QAT is current practice again:
Google released Gemma 3 in QAT int4 checkpoints (2025) trained this way for a few thousand
steps from the bf16 model, and Meta's Llama 3.2 1B / 3B "SpinQuant" and "QLoRA" variants are
QAT with rotations and with adapters respectively. QLoRA (Dettmers et al. 2023) is the cheaper
cousin and the reason NF4 exists: freeze the base in NF4 (here: the `int4-g128` GPTQ model,
or `nf4-g64`), train fp16 low-rank adapters next to it, and keep them unmerged at inference.

**Spec.** `FakeQuantLinear.quantized_weight` is the STE line; `export_fake_quant` turns the
trained module into a `QuantLinear` with identical outputs (same `quant_params`, so the codes
are exactly those the forward used). `prepare_qat(model, fmt, init_from=ptq_model)` (given)
starts QAT from the dequantized GPTQ weights; `LoRAQuantLinear.forward` adds `(α/r) · B A x` to
the frozen quantized Linear, with `B = 0` at init so training starts exactly at the quantized
model.

> **Problem (qat): 2 points**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k qat
> ```
> The STE test checks the forward uses the quantized weight and the backward delivers the
> gradient a plain Linear evaluated at that quantized weight would get; the export test
> demands identical logits before and after packing.

**Training (the only GPU time in this module).**

```bash
python -m nano_everything.quant.train qat --steps 400               # STE, from the GPTQ int4-g128 model;  ~1 min on one H200
python -m nano_everything.quant.train qat --steps 400 --lora 16     # QLoRA r=16 on the frozen GPTQ model;  ~1 min
```

Both run 400 steps of batch 64 × 256 tokens (6.5M tokens, 2% of pretraining), AdamW, cosine
1e-4 → 1e-5 (adapters: 5e-4). The STE run also trains the *fp32 model* for the same 400 steps
as a control, so "QAT helps" is measured against "more training helps":

| run | step 0 | step 400 | Δ vs fp32 base (1.2747) |
|---|---|---|---|
| GPTQ int4-g128 (PTQ, no training) | 1.2921 | – | +0.0174 |
| QAT int4-g128 from GPTQ, exported to packed int4 | 1.2928 | **1.2886** | +0.0139 |
| QLoRA r=16 (618k fp32 adapter params) on the frozen GPTQ model | 1.2921 | **1.2862** | +0.0115 |
| fp32 control: same 400 steps, no quantization | 1.2747 | 1.2743 | −0.0004 |
| fp32 control, then RTN int4-g128 | – | 1.3043 | +0.0296 |

**Notice.** QAT closes 20% of the gap and QLoRA 34%, in a minute each, while the fp32 control
gains nothing (the base model is converged at this learning rate), so the gain is the
quantizer being trained around, not extra data. The curve (`qat_tinystories.png`) is still
falling at step 400; LLM-QAT and the QLoRA paper train for orders of magnitude longer. Note
that QAT starts *above* the GPTQ model it was initialised from (1.2928 vs 1.2921): the first
forward re-rounds the GPTQ weights with fresh RTN scales, so the compensation GPTQ computed is
partly undone before training recovers it. The RTN gap is 0.030, GPTQ's is 0.017, QAT reaches
0.014 and QLoRA 0.012; the ranking "RTN < GPTQ < QAT < QLoRA ≪ fp16" at this budget is the one
you should expect, and the reason the QLoRA number is the best is that its adapters are *not*
quantized: the model has 618k more fp32 parameters than the others. The handout's table lists
them separately for that reason.

---

## §10 A Triton W4A16 kernel: dequantize inside the matmul

**Background.** `QuantLinear` so far dequantizes the whole weight to fp16 and then calls the
fp16 GEMM, which reads the 4-bit codes, writes 16-bit weights, and reads them again: three
passes where decode wants one. At batch 1 a Linear is a matrix-vector product and its time is
the time to read the weight once from HBM (Module 1, §9); a 4-bit weight is a quarter of the
bytes, so the ideal W4A16 GEMV is 4× faster than fp16. The kernel that gets there reads the
packed bytes, splits nibbles, applies the group's scale and zero point in registers, and
multiplies with the fp16 activation tile without ever materialising the fp16 weight. That is
the structure of exllama's and Marlin's kernels and of llama.cpp's `mul_mat_vec_q`.

**Spec.** Two Triton kernels behind one launcher. `_w4a16_gemv_kernel` is the batch-1 case:
one program per `(BLOCK_N = 128 output columns, K-split)`; for each 128-column group in its
slice load the packed `(128, 64)` uint8 tile, split the nibbles into the even and odd `k`
weights, and accumulate `s · (Σ_k u·x − z · Σ_k x)` with plain `tl.sum` reductions (the
zero-point term is factored out so it costs one multiply per row, not one per weight).
`_w4a16_kernel` is the small-batch case: one program per `(BLOCK_N, BLOCK_M rows, K-split)`,
same nibble split, but the dequantized tiles feed two `tl.dot` products against the even and
odd columns of the activation tile. Both write their K-split's partial sums to `y[split]`;
the launcher `w4a16_linear` (given) picks the split so the grid has about 512 programs, sums
the partials (deterministic, unlike `tl.atomic_add`), and `QuantLinear.forward` dispatches to
it for packed int4 weights with at most 64 rows on CUDA when `use_kernel` is set.

> **Problem (kernel): 3 points, GPU only**
>
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k kernel
> ```
> Checked against `x @ dequantize(W)ᵀ` for `M ∈ {1, 5, 16, 33}` (so both kernels), `g ∈ {32,
> 128}`, symmetric and asymmetric, including `K = 1344` whose last group is half-width.

**Notice.** Run `python -m nano_everything.quant.train bench`; it times each call inside a CUDA
graph so you see device time, not Python. The fp16 GEMV reaches 4.3 TB/s at n = 16384 (the
H200's HBM3e peak is 4.8), so cuBLAS *is* memory-bound and the only way to beat it is to read
fewer bytes. The reference kernel reads 3.6× fewer bytes (4-bit codes plus a scale and zero per
128 weights) and is nevertheless *slower*: 0.5–0.8× the speed of fp16 at batch 1, 0.35–0.5×
at 8 rows, pulling 740 GB/s of int4 at n = 16384 where it would need 1.2 TB/s just to break
even. It is compute-bound in the dequantization arithmetic: each weight costs a shift, a mask,
two int→float conversions and a multiply-add in fp32, and an un-tuned Triton reduction runs
those at about a tenth of the GPU's fp32 rate. Marlin gets to 3.9× of fp16 at batch 1 with
asynchronous copies, a weight layout permuted to match the tensor-core fragment order so the
nibble split is a single `lop3` and the dequantized fragment lands directly in a `mma`
register, and a careful split-K; those are engineering, not new ideas, but they are the
difference between a kernel that proves the structure and one you would ship. The
end-to-end number on the 4-layer model is the other lesson. In eager mode every format decodes
at 90-180 tok/s and the ordering is launch cost (a Linear here is a 512 × 512 or 1344 × 512
GEMV that cuBLAS finishes in 3 µs of device time, while the eager Triton path costs about 95 µs
of host time per call), so the eager column of §11 says nothing about formats. Under the
engine's CUDA graphs (Module 1, §10), which capture the quantized models unchanged, the device
time shows through: fp16 1317 tok/s, int4 with the kernel 940, int8 (dequantize, then cuBLAS)
796, W8A8 530, NF4 684. The kernel path is the fastest quantized format and still 30% behind
fp16, for the reason above; the dequantize-then-matmul formats pay an extra kernel and an
extra pass over the weight per Linear. A 45 MB model is nowhere near bandwidth-bound; the
bytes-per-token column of §11's table is what would set the rate at 7B scale.

---

## §11 Evaluation: the table

**Background.** Three measurements, each answering a different question. **Validation loss**
on fixed seeded batches (100 × 32 × 256 tokens, identical for every row) answers "how much
worse is the distribution"; perplexity is its exponential. **Bytes** (whole model; block
weights; bytes a batch-1 decode step must read) and **decode tok/s** through Module 1's engine,
eager and under its CUDA graphs (the eager number on a 4-layer model is Python launch cost;
the graph number is device time), answer "what did we buy". **Greedy agreement**
with the fp16 model (32 prompts, 32 new tokens: the fraction of prompts whose continuation is
token-identical, and the mean exact-prefix fraction) answers "does it still say the same
thing", which is what a user comparing two deployments actually notices.

**Spec.** `fixed_val_loss`, `loss_by_position`, `greedy_generate`, `agreement`,
`weight_bytes_per_token` (given). `quant/train.py eval --model {tinystories,owt}` runs the
sweep below and `report` writes `modules/16_quant/results.md` with the figures.

> **Problem (experiments): 3 points**
>
> Run `eval` for both models, `kv`, `qat` (both variants), `bench` and `outliers`, then
> `report`. Write one paragraph each on: (a) RTN vs GPTQ vs AWQ at 8 and 4 bits, (b) what
> happened to int8 W8A8 without smoothing, why per-token saves it, and why FP8 W8A8 needs
> neither, (c) how the two models differ, (d) what greedy agreement tells you that the loss
> does not, (e) where MXFP4 and NVFP4 land between `int4-g128`, `int4-g32` and fp8, and why.

**Results from the reference runs** (`modules/16_quant/results.md` has every row, both models, and
the figures; one H200, fixed 100-batch protocol, 128 calibration windows):

| fp16 | – | 1.2747 | 1.00 / 1.00 | 3.9703 | 1.00 / 1.00 | 45.4 / 90.4 | 1297 / 1177 |
| int8 | RTN | +0.0002 | 0.78 / 0.85 | +0.0002 | 0.59 / 0.71 | 22.9 / 45.6 | 794 / 703 |
| int8 | GPTQ | +0.0001 | 0.88 / 0.91 | +0.0002 | 0.72 / 0.80 | 22.9 / 45.6 | 739 / 715 |
| int8 | AWQ | +0.0002 | 0.84 / 0.92 | +0.0002 | 0.66 / 0.76 | 22.9 / 45.6 | 802 / 715 |
| fp8 e4m3 weight-only | RTN | +0.0017 | 0.56 / 0.69 | +0.0017 | 0.47 / 0.66 | 22.9 / 45.6 | 878 / 784 |
| FP8 W8A8 per-token | – | +0.0045 | 0.34 / 0.58 | +0.0051 | 0.22 / 0.43 | 22.9 / 45.6 | 852 / 819 |
| FP8 W8A8 per-tensor | no smoothing | +0.0054 | 0.47 / 0.61 | +0.0055 | 0.25 / 0.38 | 22.7 / 45.4 | 894 / 895 |
| W8A8 per-token | SmoothQuant | +0.0015 | 0.53 / 0.75 | +0.0017 | 0.56 / 0.67 | 22.9 / 45.6 | 532 / 506 |
| W8A8 per-tensor | SmoothQuant | +0.0294 | 0.47 / 0.66 | +0.0374 | 0.09 / 0.27 | 22.9 / 45.6 | 526 / 485 |
| W8A8 per-tensor | no smoothing | +0.3406 | 0.03 / 0.30 | +0.3303 | 0.00 / 0.09 | 22.9 / 45.6 | 526 / 509 |
| int4-g32 | RTN | +0.0185 | 0.12 / 0.39 | +0.0168 | 0.09 / 0.26 | 18.5 / 41.2 | 950 / 832 |
| int4-g32 | GPTQ | +0.0111 | 0.22 / 0.37 | +0.0119 | 0.16 / 0.34 | 18.5 / 41.2 | 883 / 838 |
| int4-g32 | AWQ | +0.0165 | 0.22 / 0.42 | +0.0164 | 0.22 / 0.34 | 18.5 / 41.2 | 882 / 829 |
| int4-g128 | RTN | +0.0297 | 0.03 / 0.30 | +0.0273 | 0.03 / 0.19 | 17.1 / 39.8 | 848 / 801 |
| int4-g128 | GPTQ | +0.0174 | 0.12 / 0.39 | +0.0191 | 0.12 / 0.37 | 17.1 / 39.8 | 823 / 826 |
| int4-g128 | AWQ | +0.0272 | 0.09 / 0.33 | +0.0262 | 0.03 / 0.20 | 17.1 / 39.8 | 939 / 817 |
| int4-g128 | QAT (STE, 400 steps) | +0.0139 | 0.12 / 0.37 | – | – | 17.1 / – | 931 / – |
| int4-g128 | QLoRA r=16 (400 steps) | +0.0116 | 0.09 / 0.32 | – | – | 19.5 / – | 683 / – |
| mxfp4 (e2m1, e8m0/32) | RTN | +0.0391 | 0.03 / 0.26 | +0.0368 | 0.09 / 0.22 | 17.0 / 39.7 | 510 / 441 |
| mxfp4 | GPTQ | +0.0250 | 0.12 / 0.41 | +0.0281 | 0.09 / 0.19 | 17.0 / 39.7 | 502 / 468 |
| nvfp4 (e2m1, e4m3/16) | RTN | +0.0235 | 0.03 / 0.30 | +0.0221 | 0.03 / 0.20 | 17.3 / 40.1 | 495 / 479 |
| nvfp4 | GPTQ | +0.0155 | 0.28 / 0.50 | +0.0171 | 0.28 / 0.49 | 17.3 / 40.1 | 504 / 476 |
| nf4-g64 | RTN | +0.0227 | 0.03 / 0.28 | +0.0215 | 0.12 / 0.26 | 17.5 / 40.3 | 680 / 616 |

- (a) *RTN vs GPTQ vs AWQ.* At int8 all three are lossless (+0.0001 to +0.0002) and the
  calibration run buys nothing. At int4 GPTQ is best on both models and at both group sizes,
  cutting RTN's penalty by 30–60%; AWQ removes 10–35% of it. Group size is the other lever:
  `g32` RTN (+0.019) already beats `g128` GPTQ's RTN baseline (+0.030) at a cost of one extra
  bit per weight; the two knobs trade bits for calibration compute. NF4 at `g64` lands between
  int4-g128 RTN and int4-g32 RTN, as its bit budget (4.6 bits) suggests. The QAT and QLoRA
  rows then show what 400 steps of training buy on top of GPTQ: another 20–35% of the gap.
- (b) *W8A8.* Per-tensor int8 activations without smoothing are catastrophic (+0.34 nats on
  TinyStories, perplexity 3.58 → 5.03; +0.33 on OpenWebText, 53 → 74); SmoothQuant alone brings
  that to +0.029 / +0.037, per-token scaling brings it to +0.0015 / +0.0017, within noise of
  weight-only int8. §6 has the reason. FP8 W8A8 needs none of it: per-token **+0.0045 /
  +0.0051**, per-tensor +0.0054 / +0.0055, with no calibration and no folding. It is three times
  the loss of the *smoothed* int8 path, because 3 mantissa bits round every activation by up to
  6%, and a sixtieth of the *unsmoothed* one. In practice that trade (a fixed, small, outlier-proof
  error with no calibration step) is why FP8 is the serving default on every GPU that has it,
  and int8 + SmoothQuant the fallback on the ones that do not.
- (c) *The two models.* The OpenWebText model (45M parameters, 32k vocabulary, loss 3.97) and
  the TinyStories one (23M, 10k vocabulary, loss 1.27) share the same four blocks and lose
  almost the same absolute amount at every setting: +0.019 vs +0.017 at int4-g128 GPTQ,
  +0.017 vs +0.016 at NVFP4 GPTQ, +0.330 vs +0.341 for unsmoothed W8A8, +0.0017 for both at fp8
  weight-only and +0.0051 vs +0.0045 for FP8 W8A8.
  Relative to the base loss that is a three times smaller change for OWT, but the KL to the
  fp16 model (which is what Δ loss approximates) is the quantity that matters and it is the
  same, so the quantization error here is a property of the blocks, not of the data. What does
  differ is the greedy agreement: at int8 OWT keeps 59% of its continuations where
  TinyStories keeps 78%, because a 53-perplexity model has many more near-ties among its top
  tokens than a 3.6-perplexity one. AWQ also behaves differently: its `α` search picks
  0.0-0.15 for OWT's attention inputs (that is, almost RTN), and on OWT AWQ at int4-g128 is
  no better than RTN on agreement. The literature's finding that larger models quantize *more*
  gracefully at the same bits is about parameter count; these two differ in vocabulary and
  data, not depth or width, so do not read the comparison as a scaling law.
- (d) *Agreement vs loss.* int8 changes the loss by +0.0002 and still rewrites the greedy
  continuation of one prompt in five; int4-g128 GPTQ at +0.017 rewrites seven in eight.
  Greedy decoding amplifies near-ties: a 0.001-nat shift of one logit flips a token and
  everything after it. The showcase (below) checks whether the *rewritten* stories are still
  well-formed, and they are at roughly the fp16 model's own rate (69-81% against 72%; the
  text checks catch the base model's repetition loops, which are not a quantization effect).
  So "identical output" is the wrong bar for a quantized model and the right one for an engine
  (Module 1): the former changes the distribution by a measured, small amount; the latter must
  not change it at all. The QAT and QLoRA rows make the same point from the other side: 400
  steps of fine-tuning recover a fifth to a third of the int4 loss gap, and leave agreement
  where it was, because the fine-tuned model is a slightly *different* good model rather than a
  closer copy of the fp16 one.
- (e) *MXFP4 and NVFP4.* Plain rounding is unkind to MXFP4: +0.039 / +0.037, worse than
  int4-g128 RTN (+0.030 / +0.027) at almost the same bytes, because its power-of-two scale
  leaves up to a quarter of each block's range unused or saturated and e2m1 has only 15
  values. GPTQ repairs a third of that (+0.025 / +0.028), which is how gpt-oss can ship in
  it: the format assumes a quantization-aware or error-compensating pipeline, not RTN. NVFP4
  is the better format on every row: RTN +0.024 / +0.022 (NF4's level, better than int4-g128
  RTN), GPTQ **+0.016 / +0.017**, the best 4-bit-class result after `int4-g32` GPTQ (+0.011 /
  +0.012, which spends 5.25 bits per weight against NVFP4's 4.5), and the highest greedy
  agreement of any 4-bit row on both models (0.28 identical, 0.50 prefix). Blocks of 16 with
  an e4m3 scale track local magnitude as well as `g32` does with an fp32 scale and a zero point,
  at 0.75 bit less. The tok/s column for the MX rows measures the simulation (a gather-based
  dequantizer) and says nothing about the formats; on Blackwell they run at twice the fp8 rate.
  The ordering the table gives, NVFP4 ≥ int4-g128 > MXFP4 at equal bytes with GPTQ, matches
  what NVIDIA and the gpt-oss release report at 100-1000× the scale.

**Notice.** When you evaluate a quantized model in an RL loop, measure the thing you will
use. If rollouts are sampled at temperature 1, the loss (a KL to the fp16 model's
distribution, roughly) is the right number and 0.017 nats is small. If you decode greedily
for a benchmark, agreement rates like those above mean the quantized model is a *different
policy* on most prompts, and a 0.5-point benchmark change between the two is noise, not a
quantization effect. Module 1's §14 Notice said "compare distributions, not samples" about
sampling seeds; the same sentence applies to formats.

---

## Try it

The released quantized checkpoints are `data/quant/ckpt/tinystories_{int8,int4g128_gptq,int4g128_awq,fp8_w8a8,w8a8_smooth,int4g128_qat,int4g128_qlora}.pt`
(17–23 MB each) and `data/quant/ckpt/owt_{int8,int4g128_gptq,int4g128_awq,fp8_w8a8,w8a8_smooth}.pt`, where
`bash scripts/download_checkpoints.sh quant` puts them and where `play` looks by default;
`quantize` rebuilds any of them in seconds from the base model. `play` runs on CPU in a few
seconds (the reference model then runs in fp32; the quantized one dequantizes on the fly, or
caches the dequantized weights with `--cache-dequant`) and on a GPU with `--kernel` for the
Triton path.

```bash
# the int4-g128 GPTQ model next to the fp16 one, differing tokens highlighted
python -m nano_everything.quant.train play --format int4-g128 --method gptq --prompt "Once upon a time"

# other released formats; several prompts; the OpenWebText model
python -m nano_everything.quant.train play --format int8 --method rtn --prompt "The dog ran into the"
python -m nano_everything.quant.train play --format fp8-w8a8 --method fp8 --prompt "The cat was hungry, so"
python -m nano_everything.quant.train play --method smooth --prompt "Tom had a big red ball." --prompt "The cat was hungry, so"
python -m nano_everything.quant.train play --owt --format int4-g128 --method gptq --prompt "The history of the city begins"

# make your own: any format × method, then play it (here: simulated NVFP4 with GPTQ)
python -m nano_everything.quant.train quantize --model tinystories --format nvfp4 --method gptq --eval
python -m nano_everything.quant.train play --format nvfp4 --method gptq --prompt "Once upon a time"
```

What the first command printed (CPU; colour markers replaced by brackets: `{…}` is the fp16
token, `[…]` the quantized one at the same position):

```
checkpoint: data/quant/ckpt/tinystories_int4g128_gptq.pt   (int4-g128 weights, GPTQ; lm_head int8, embeddings int8)
device: cpu   reference: fp32 (fp16 on a GPU)   quantized matmuls: dequantize + matmul
model bytes:   reference   45.4 MB (fp16)   quantized   17.1 MB   (2.66x smaller; block weights 24.9 → 6.7 MB, 3.7x)
val loss:      quantized 1.2921 (from the checkpoint's own evaluation)

prompt: 'Once upon a time'
       fp32: , there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. {Lily} was very excited to see what was inside.
Lily opened the box and found a big, red ball. She was so happy and started to play with
  quantized: , there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room.[ She] was very excited to see what was inside.
Lily opened the box and found a big, red ball. She was so happy and started to play with
  64 greedy tokens; identical for the first 32; 63/64 positions match  |  fp32 89 tok/s, quantized 36 tok/s (plain full-context loop on cpu)
```

One token differs ("Lily" → "She") and the story re-converges. The FP8 W8A8 command shows
the other typical pattern, identical for 45 tokens and then a different, equally well-formed
ending:

```
prompt: 'The cat was hungry, so'
       fp32: it went to find some food. It found a big bowl of food. The cat was very happy. It started to eat the food. But then, something unexpected happened. The food started to move!
The cat was{ very}{ surprised}{.}{ It}{ was}{ not}{ a}{ food}{,}{ but}{ a}{ big}{,}{ friendly}{ dog}{!}{ The}{ dog}{ was}
  quantized: it went to find some food. It found a big bowl of food. The cat was very happy. It started to eat the food. But then, something unexpected happened. The food started to move!
The cat was[ scared][.][ It][ did][ not][ know][ what][ to][ do][.][ It][ tried][ to][ eat][ the][ food][,][ but][ it]
  64 greedy tokens; identical for the first 45; 45/64 positions match  |  fp32 66 tok/s, quantized 31 tok/s (plain full-context loop on cpu)
```

The CPU speeds are the dequantize-then-matmul path (for the FP8 model, fp32 emulation of the
fp8 GEMM); `--cache-dequant` makes the quantized model as fast as the
reference on CPU at the cost of the memory saving, and `--kernel` on a GPU uses §10.

![six prompts: fp16 vs int8 vs int4-g128 GPTQ vs W8A8 SmoothQuant, differing tokens in red](results/showcase_gallery.gif)

The gallery is picked by `modules/16_quant/make_showcase.py`, not by hand: 32 prompts × 5
released models, greedy, 32 tokens; a continuation is *well-formed* when at least 95% of its
words occur in the TinyStories validation text and no word 3-gram repeats, and the headline
per model is the share of prompts whose 32 tokens are identical to fp16's. Three kept prompts
are ones where every quantized model agrees with fp16 token for token, three are ones where
int4 GPTQ diverges early while every model's text stays well-formed. The per-format
agreement rates, every candidate's exact prefix length and the worst divergences verbatim are
in `modules/16_quant/results/showcase.md`.

---

## Appendix A: how this maps to the real system

Named systems: GPTQ (Frantar et al. 2022; `IST-DASLab/gptq`, AutoGPTQ / GPTQModel), AWQ (Lin
et al. 2023; `mit-han-lab/llm-awq`, AutoAWQ), SmoothQuant (Xiao et al. 2022;
`mit-han-lab/smoothquant`), LLM.int8 and NF4 / QLoRA (Dettmers et al. 2022, 2023;
`bitsandbytes`), llama.cpp k-quants (`ggml-quants.c`), Marlin / exllama W4A16 kernels, vLLM
and TensorRT-LLM FP8 serving, KIVI (Liu et al. 2024), LLM-QAT (Liu et al. 2023),
DeepSeek-V3 FP8 training. Verdicts: SAME = the mechanism matches up to scale; SIMPLIFIED =
same mechanism with a real-system detail dropped (what the real one is); OMITTED = a
load-bearing component with no counterpart here (why).

| Component | This module (`quant/reference.py`) | Real system | Verdict |
|---|---|---|---|
| Model / data | The base 4-layer `TransformerLM` (TinyStories 10k BPE, OpenWebText 32k BPE), quantized from the outside by swapping `Linear` / `Embedding` | Any HF checkpoint; GPTQ / AWQ / bitsandbytes replace `nn.Linear` with `QuantLinear` classes (`auto_gptq/nn_modules/qlinear/`, `awq/modules/linear/`, `bitsandbytes/nn/modules.py`) | SAME (scale) |
| §1 int grids, group-wise scales | `quant_params` / `encode` / `decode`: symmetric or asymmetric, per-tensor / per-channel / group `g`, fp32 scale + uint8 zero, int4 nibble packing | GPTQ: fp16 scales, zeros packed 4-bit, `g_idx` for act-order (`qlinear_cuda.py`); AWQ: fp16 scales, packed zeros, an interleaved column order for its kernel; llama.cpp `Q4_0`: fp16 scale per 32, `Q4_K`: 6-bit sub-scales under an fp16 super-scale per 256 | SIMPLIFIED (fp32 scales, unpacked zeros, no super-blocks) |
| §1 fp8 weights | `e4m3` / `e5m2` codes with a per-channel (or per-tensor) `amax / 448` scale | vLLM / TensorRT-LLM FP8 weights: per-tensor or per-channel static scales (`vllm/model_executor/layers/quantization/fp8.py`); `-FP8` Hub checkpoints | SAME |
| §5 FP8 W8A8 | `FP8Linear`: `e4m3` weights with per-channel or per-tensor scales, dynamic per-token (or per-tensor) `e4m3` activations, `torch._scaled_mm` with row-wise scales (fp32 accumulate) | vLLM `Fp8LinearMethod` (`apply_fp8_linear`: dynamic per-token activation scales by default on Hopper, optional static scales from calibration; CUTLASS / cuBLASLt fp8 GEMM); TensorRT-LLM FP8 (static per-tensor activation scales from a calibration pass) | SAME (dynamic); OMITTED (static calibrated activation scales, a calibration pass over `amax`) |
| §1 / §7 MXFP4, NVFP4 | `e2m1` codes (RNE, saturate at 6), MXFP4 `e8m0` scale per 32 (`2^(⌊log₂ amax⌋ − 2)`), NVFP4 `e4m3` scale per 16 under a per-tensor fp32 scale; simulated (quantize → dequantize) through RTN / GPTQ | OCP MX spec v1.0 (same scale rule); gpt-oss MXFP4 MoE weights (`openai/gpt-oss`, blocks of 32 along the input dimension, scales stored as `uint8` e8m0); TensorRT Model Optimizer `NVFP4` (same two-level scale, with a calibrated per-tensor scale); `torchao/prototype/mx_formats`; Blackwell `mma` with block scales | SAME (bit-level format); OMITTED (the Blackwell kernels and the MX *activation* quantization that makes W4A4 run at fp4 rate) |
| §1 NF4 | bitsandbytes' 16-value grid, absmax per block of 64, `argmin` lookup | `bitsandbytes` `quantize_4bit(quant_type="nf4")`, block 64, plus double quantization of the absmax to 8 bits | SIMPLIFIED (no double quantization) |
| §2 RTN, embeddings, head | Block Linears at the main format, `lm_head` int8 with the same method, embeddings int8 per row | GPTQ / AWQ releases: head and embeddings usually fp16; llama.cpp `Q4_K_M`: `output.weight` Q6_K, `token_embd` Q4_K | SIMPLIFIED (one policy; the real ones are per-tensor-type choices) |
| §3 Hessian collection | `Calibrator`: forward hooks, running `2/n Σ x xᵀ`, block-by-block on the partially quantized model | `gptq.py: GPTQ.add_batch`, same formula and same sequential-block loop (`llama_sequential`) | SAME |
| §3 GPTQ | `gptq_quantize`: dead columns, 1% damping, Cholesky of `H⁻¹` (upper), blocks of 128, group parameters from the compensated columns | `gptq.py: GPTQ.fasterquant`, identical; plus `actorder` (quantize columns by decreasing `H_ii`, needs `g_idx`) and `static_groups` | SIMPLIFIED (no act-order; Appendix B) |
| §4 AWQ scale search | Per scale group: `s = mean\|x\|^α / √(max·min)`, `α` on a 21-point grid, loss = Σ over the group's Linears of the layer output error on sampled inputs; folded into RMSNorm gains or the previous Linear's rows | `awq/quantize/auto_scale.py`: same `s` and grid (`n_grid=20`); the loss is on the *block* output (`module2inspect`, e.g. the whole attention for qkv); `auto_clip.py` then grid-searches a per-channel clipping of `max\|w\|`; `scale_ln_fcs` / `scale_fc_fc` are the same folds | SIMPLIFIED (per-Linear loss, no clipping search) |
| §6 SmoothQuant | `smooth_scale`: `max\|x\|^α / max\|W\|^(1−α)`, `α = 0.5`, `max\|x\|` from calibration, folded as in §4 | `smoothquant/smooth.py: smooth_ln_fcs`, same formula and `α`; activation stats from 512 calibration samples (`calibration.py`) | SAME |
| §6 int8 W8A8 | `W8A8Linear`: per-channel int8 weights, dynamic per-token (or per-tensor) int8 activations, `torch._int_mm` | SmoothQuant's `W8A8Linear` (`fake_quant.py`) with the same `per_token` / `per_tensor` modes; TensorRT-LLM / vLLM int8 kernels use *static* per-tensor activation scales calibrated offline | SAME (dynamic); OMITTED (static calibrated activation scales) |
| §8 KV-cache quantization | Per-(token, head) int8 / int4 / fp8 scales on K after RoPE and on V; measured by fake quantization in a flat forward | Module 1's `KVPool(kv_dtype=fp8)` (bit-identical fp8 branch); vLLM `--kv-cache-dtype fp8` with *static per-layer* `k_scale, v_scale`; KIVI: per-channel K and per-token V at 2 bits, grouped, with a small fp16 residual window | SAME (Module 1 scheme); SIMPLIFIED (no per-channel K, no residual window) |
| §9 QAT | `FakeQuantLinear`: STE `w + (fq(w) − w).detach()`, scale recomputed each step, init from the GPTQ model, 400 steps, exported exactly | LLM-QAT: same STE on weights (and activations, KV) with data-free distillation from the fp model for 100k steps; `torchao` `Int4WeightOnlyQATQuantizer` recomputes scales per step the same way | SIMPLIFIED (weights only, no distillation, 2% of pretraining tokens) |
| §9 QLoRA | `LoRAQuantLinear`: frozen `QuantLinear` + `(α/r) B A x`, `B = 0` init, adapters fp32, unmerged | QLoRA: frozen NF4 base with double quantization, bf16 LoRA on every Linear, paged optimizers; adapters stay unmerged at inference or are merged into a dequantized copy | SAME (mechanism); SIMPLIFIED (int4-g128 GPTQ base instead of NF4; no paged optimizer) |
| §10 W4A16 kernel | Triton: nibble split, in-register dequant, `tl.dot` against even/odd activation columns, split-K with per-split partial sums; a separate GEMV kernel for batch 1 | Marlin (`vllm/.../marlin`): `cp.async` pipelining, a weight layout permuted to the `mma.sync` fragment order, split-K with a tiny reduction kernel, 16× fewer scale loads; exllama `q4_matmul`; llama.cpp `mul_mat_vec_q` (dp4a / int8 dot products) | SIMPLIFIED (same dataflow, none of the layout and pipelining work; §10 Notice quantifies the cost) |
| §11 evaluation | Fixed-batch val loss, bytes (actual storage), batch-1 decode tok/s through Module 1's engine, greedy 32-token agreement with fp16 on 32 prompts | Papers: WikiText-2 / C4 perplexity at 2048 context and downstream accuracy (`lm-eval-harness`); engines: throughput and latency under load | SIMPLIFIED (the agreement metric is this module's addition; see §11 (d)) |
| Inference integration | Module 1's `LLMEngine` serves the swapped model unchanged (it calls `layer.attn.q_proj(h)` etc.) | vLLM / SGLang select a quantization method per checkpoint (`quantization=` config), with fused kernels per format | SAME (by construction of Module 1) |
| FP8 training | none; everything here is post-training on an fp32 checkpoint | DeepSeek-V3 (2024): fp8 `e4m3` GEMMs for every Linear in the forward and backward passes, activations scaled per 1×128 tile and weights per 128×128 block (so one outlier cannot flatten a row or a column), fp32 accumulation promoted to CUDA cores every 128 elements, bf16 master weights and optimizer states; the released checkpoint is the same `e4m3` + block-scale layout | OMITTED (needs a training run; §5's per-token / per-channel scales are the serving-time coarse version of its tiles) |
| llama.cpp k-quants | none (`int4-g32` is the closest: fp32 scale + uint8 zero per 32) | `Q4_K_M` (`ggml-quants.c`): super-blocks of 256 with an fp16 scale and min, 6-bit sub-scales and sub-mins per 32, 4.5 bits per weight; `Q6_K` for `output.weight` and some `v` / `down` projections; importance-matrix (`imatrix`) weighting of the rounding, which is GPTQ-lite | OMITTED (a storage layout and a mixed-precision policy; the quantization mechanism is RTN with an importance weight) |
| Mixed precision per layer | one format for all block Linears | llama.cpp `Q4_K_M` (above); AutoGPTQ / vLLM `compressed-tensors` allow per-layer configs | OMITTED (a search problem on top of the mechanism) |
| 2-bit and vector quantization | 4 bits is the lowest format | QuIP# (incoherence processing + lattice codebooks), AQLM (additive multi-codebook), GPTQ at 2 bits with large calibration sets | OMITTED (different mechanism: codebooks, not scalar grids; nothing below 4 bits is deployed at scale) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 formats | `bitsandbytes/functional.py` (`create_normal_map`, `quantize_4bit`); llama.cpp `ggml-quants.c` (`quantize_row_q4_0`, `quantize_row_q4_K`) |
| §3 GPTQ | `IST-DASLab/gptq/gptq.py` (`add_batch`, `fasterquant`), `quant.py` (`Quantizer.find_params`) |
| §4 AWQ | `llm-awq/awq/quantize/auto_scale.py` (`auto_scale_block`, `_search_module_scale`, `apply_scale`), `auto_clip.py` |
| §5 FP8 W8A8 | `vllm/model_executor/layers/quantization/fp8.py` and `utils/w8a8_utils.py` (`apply_fp8_linear`, `per_token_group_quant_fp8`); PyTorch `torch._scaled_mm` |
| §6 SmoothQuant | `smoothquant/smooth.py`, `fake_quant.py` (`W8A8Linear`, `quantize_activation_per_token_absmax`) |
| §7 MXFP4 / NVFP4 | OCP Microscaling Formats Specification v1.0 (§5.3, "scaling"); `openai/gpt-oss` `gpt_oss/torch/weights.py` (MXFP4 unpacking); `torchao/prototype/mx_formats/mx_tensor.py` (`to_mx`), `nvfp4_tensor.py` |
| §8 KV | Module 1 `engine_reference.KVPool._quantize`; vLLM `attention/layer.py` (`k_scale`, `v_scale`); KIVI `quant/new_pack.py` |
| §9 QAT / QLoRA | `torchao/quantization/qat/`; `bitsandbytes/nn/modules.py` (`Linear4bit`), `peft/tuners/lora/bnb.py` |
| §10 kernel | `vllm/model_executor/layers/quantization/utils/marlin_utils.py` and the Marlin CUDA source; `exllamav2/exllamav2_ext/cuda/q_gemm.cu`; Triton tutorial `03-matrix-multiplication.py` |

## Appendix B: extensions

- **AWQ clipping search** (~40 lines): for each Linear, grid-search a per-output-channel
  clip of `max|w|` (`auto_clip.py`'s 20 steps down to 50% of the range) before `quant_params`,
  scoring with the same layer output error. Turns the §4 SIMPLIFIED row into SAME; measure
  whether AWQ then catches GPTQ at `int4-g128`.
- **GPTQ act-order** (~30 lines plus a `g_idx` in `QTensor`): permute columns by descending
  `H_ii` before the column loop and store the permutation; the dequantizer and the §10 kernel
  then index scale groups through `g_idx`. Known to matter most at 3 bits.
- **AWQ + GPTQ**: fold AWQ's `s`, then run `gptq_quantize` on the scaled weight with the
  rescaled Hessian `diag(1/s) H diag(1/s)`. Two complementary mechanisms; compare with each
  alone at `int4-g128` and `mxfp4`.
- **Static activation scales** for W8A8: calibrate one `s_x` per Linear on the calibration
  set (`act_absmax / 127`, or `/ 448` for fp8) and compare with the dynamic per-token variant;
  this is what TensorRT-LLM's int8 and FP8 recipes do, and what `--act_quant per_tensor`
  without smoothing showed int8 cannot afford without §6 (and fp8 can, §5).
- **DeepSeek-style fine-grained FP8** (~30 lines): per-1×128-tile activation scales and
  per-128×128-block weight scales in `FP8Linear`, emulated; compare with per-token /
  per-channel on the unsmoothed per-tensor failure case.
- **MX activations (W4A4)**: quantize the activations of `FP8Linear`'s forward to MXFP4 blocks
  of 32 along `K` as well and measure the loss; this is the format Blackwell runs at its
  headline rate, and the reason gpt-oss keeps attention in higher precision.
- **KIVI-style KV**: per-channel scales for K (over the last 32 tokens, with a fp16 residual
  window) and per-token for V, at 2 bits; measure the by-position curve.
- **Make the kernel fast**: do the nibble split and dequantization in packed fp16 pairs
  (the `lop3` trick: `(u | 0x6400)` as a fp16 bit pattern is `1024 + u`, so one subtraction
  dequantizes two weights) instead of fp32 conversions; a permuted packed layout so a tile's
  nibbles land in `mma` fragment order; `num_stages` / `num_warps` tuning. Target: 2× over
  fp16 at n = 8192, M = 1 (the reference is at 0.7×).
- **3-bit formats** (one line, because nobody deploys them): `parse_format("int3-g128")` already
  works; in the reference runs int3-g128 lost +0.147 (RTN) / +0.091 (GPTQ) nats on TinyStories
  and +0.134 / +0.096 on OpenWebText, stored unpacked at more bytes than int4, which is the
  argument against them in one row.
- **Perplexity at 2048 context** on WikiText-2 with the OWT model (needs the §13 kernel from
  Module 1 or a lot of memory) to connect the numbers here to the ones in the papers.

## Appendix C: scoring

| Section | pts |
|---|---|
| §1 formats (incl. the §7 e2m1 test) | 3 |
| §2 rtn | 2 |
| §3 gptq | 4 |
| §4 awq | 3 |
| §5 fp8_w8a8 | 2 |
| §6 smoothquant | 3 |
| §8 kv_cache | 2 |
| §9 qat | 2 |
| §10 kernel (GPU) | 3 |
| §11 experiments (incl. §7's paragraph) | 4 |
| **Total** | **28** |

Full marks: `QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py` is green on a machine
with one GPU, and `modules/16_quant/results.md` has your tables.
