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
well under one GPU-hour, and every section but §9 and §10 runs on a CPU.

**Contents.**
[0. Why a researcher should build this](#0-why-a-researcher-should-build-this) ·
[1. Setup](#1-setup) ·
[§1 Number formats](#1-number-formats) ·
[§2 Round-to-nearest and the quantized model](#2-round-to-nearest-and-the-quantized-model) ·
[§3 GPTQ](#3-gptq-compensate-the-rounding-error-with-the-hessian) ·
[§4 AWQ](#4-awq-scale-the-salient-channels-before-rounding) ·
[§5 FP8 W8A8](#5-fp8-w8a8-the-serving-default) ·
[§6 SmoothQuant and int8 W8A8](#6-smoothquant-and-int8-w8a8-quantizing-the-activations-too) ·
[§7 MXFP4 and NVFP4](#7-block-scaled-4-bit-floats-mxfp4-and-nvfp4) ·
[§8 KV-cache quantization](#8-kv-cache-quantization) ·
[§9 QAT](#9-quantization-aware-training-short) ·
[§10 A Triton W4A16 kernel](#10-a-triton-w4a16-kernel-dequantize-inside-the-matmul) ·
[§11 Evaluation](#11-evaluation-the-table) ·
[Try it](#try-it) ·
[A. Real system](#appendix-a-how-this-maps-to-the-real-system) ·
[B. Extensions](#appendix-b-extensions) ·
[C. Scoring](#appendix-c-scoring) ·
[D. Answers](#appendix-d-answers-to-the-written-problems) ·
[References](#references)

**What you will learn.** After this module you can

- write the quantize / dequantize pair for integer, fp8, NF4 and block-scaled e2m1 grids with
  per-tensor, per-channel and group-wise scales, and account for every bit a "4-bit" weight
  really costs on disk and in a decode step (§1, §2; the formats and rtn tests, the written
  accounting at Llama-3-8B shapes);
- implement GPTQ from the Optimal Brain Surgeon update and explain why one Cholesky factor
  serves every row and why the column order is a free parameter (§3; the gptq tests check the
  error against RTN on held-out inputs);
- apply the scaling identity $W x = (W S)(S^{-1} x)$ in both directions: AWQ to protect
  salient weight columns and SmoothQuant to move activation outliers into the weights (§4,
  §6; the fold test demands the network function be unchanged to 1e-4);
- build FP8 and int8 W8A8 Linears with dynamic activation scales and say, with numbers, why
  a floating grid needs no smoothing (§5, §6);
- quantize a KV cache per (token, head) bit-identically to Module 1's engine, and train
  through a quantizer with the straight-through estimator (§8, §9);
- write a Triton kernel that dequantizes nibbles inside the GEMM and read its bandwidth
  against the fp16 GEMV's (§10; the kernel tests run on a GPU).

**Budget.** Points are coding + written; hours assume you have done the base module.

| Section | Points (code + written) | Hours | Compute |
|---|---|---|---|
| §1 formats | 3 + 2 | 2.5 | CPU |
| §2 rtn | 2 + 2 | 1.5 | CPU |
| §3 gptq | 4 + 2 | 3 | CPU |
| §4 awq | 3 + 1 | 2 | CPU |
| §5 fp8 | 2 + 1 | 1 | CPU |
| §6 smoothquant | 3 | 1.5 | CPU |
| §7 mx | 0 + 1 | 0.5 | CPU |
| §8 kv_cache | 2 + 1 | 1 | CPU |
| §9 qat | 2 | 1 | 2 GPU-minutes |
| §10 kernel | 3 + 1 | 3 | GPU (tests and `bench`) |
| §11 experiments | 4 | 2 + waiting | under 1 GPU-hour for both models |
| **Total** | **28 + 11 = 39** | ~19 | |

---

## 0. Why a researcher should build this

Every model you download in 2025 comes in `FP8`, `GPTQ-Int4`, `AWQ`, `MXFP4`, `NVFP4`, `NF4`
or `Q4_K_M` form, and every serving engine has a `--quantization` flag. The ideas behind those
flags are small and each one leaks into research:

| Quantization idea | Where it shows up in your experiments |
|---|---|
| Group-wise scales, asymmetric grids | why 4-bit models have "4.5 bits per weight"; what `g128` in a model name means |
| GPTQ's Hessian compensation [1] | why a calibration set matters, and what it can and cannot fix |
| AWQ's activation-aware scaling [4] | why "which weights matter" is a property of the activations, not the weights |
| FP8 W8A8 [8] | why a floating grid makes activation quantization trivial, and why FP8 lost to int8 on *weights* |
| SmoothQuant and int8 W8A8 [5, 6] | activation outliers; why per-tensor int8 activations fail and per-token works |
| MXFP4 / NVFP4 block-scaled floats [9, 10, 11] | what "4-bit" means on Blackwell; why a power-of-two block scale costs quality and an e4m3 one does not |
| KV-cache quantization [12] | where the trainer-vs-inference logprob mismatch of an RL loop can come from |
| QAT with a straight-through estimator [13, 14, 15] | why a few hundred fine-tuning steps recover what PTQ lost, and why not all of it |
| W4A16 GEMV kernels [16] | why decode is memory-bound and weight bytes, not FLOPs, set the token rate |
| Greedy agreement vs validation loss | why a 0.02-nat loss change can flip most greedy continuations, and what that does and does not mean |

![Figure 1](results/fig_group_quant.png)

*Figure 1. Where the quantization parameters live. Per-tensor: one scale and zero point for
the whole matrix. Per-channel: one pair per output row. Group-wise: one pair per $g$
consecutive input columns of a row, the layout of every modern 4-bit checkpoint. Right: one
int4-g128 group as stored, two codes per byte plus an fp32 scale and a uint8 zero, which is
where the $4 + 40 / g$ bits per weight of eq. 5 come from.*

The deliverable is a *table*: (format, method) × (val loss, Δ, bytes, tok/s, agreement) for
the 22.7M-parameter TinyStories model and the 45M-parameter OpenWebText model, with every
number produced by code you wrote and tested.

**The recommended path.** §1–§6 and §11 are the core (formats, RTN, GPTQ, AWQ, FP8 W8A8,
SmoothQuant, evaluation). §7 (MXFP4 / NVFP4) is a short measurement on top of §1. §8 (KV
cache) reuses Module 1's FP8 pool and is short. §9 (QAT) and §10 (the kernel) are each one
idea; do §10 if you did Module 1's kernels.

**What you will not build.** Mixed-precision search per layer, llama.cpp's k-quant
super-blocks, FP8 *training*, 2-bit and codebook methods (QuIP# [21], AQLM [22]), 3-bit
formats (not deployed anywhere that matters), or a serving integration beyond what Module 1's
engine already gives for free (it runs the quantized model as is, §11). Appendix A says what
each real system does instead.

---

## 1. Setup

```
nano_everything/quant/skeleton.py    ← you implement this: each stub has a spec docstring and a step-by-step TODO
nano_everything/quant/reference.py   ← full solution; peek only after a section passes
nano_everything/quant/train.py       ← quantize / eval / kv / qat / bench / outliers / report / play CLI
modules/16_quant/make_skeleton.py    ← regenerates the skeleton from the reference
modules/16_quant/make_figures.py     ← Figures 1–3 of this handout (schematics; no GPU)
modules/16_quant/make_showcase.py    ← the scored showcase gallery
modules/16_quant/test_quant.py       ← the grader, one group per section
modules/16_quant/README.md           ← this handout (handout.pdf is the same text typeset)
modules/16_quant/results.md          ← numbers and figures from the reference runs
modules/16_quant/results/            ← the figures, the showcase GIFs and showcase.md
```

Select the implementation with an environment variable:

```bash
QUANT_IMPL=skeleton  python -m pytest modules/16_quant/test_quant.py -k formats      # your code
QUANT_IMPL=reference python -m pytest modules/16_quant/test_quant.py                 # sanity check the grader
```

The model always comes from `nano_everything.core.modules` and is never edited: quantization
swaps its `Linear` and `Embedding` sub-modules for quantized ones from the outside. Tests run
on CPU in about five seconds; the §10 kernel tests need a GPU and skip otherwise (the §5 FP8
GEMM test checks `torch._scaled_mm` against its emulation when a GPU is present). The tiny
test model is vocab 97, context 64, d_model 32, 2 layers, 4 heads. Data and checkpoints live
under `data/quant/` (the root README explains `NANO_DATA`); pick a GPU with
`CUDA_VISIBLE_DEVICES` for §9–§11.

**What you get for free.** `QuantFormat` / `parse_format` (format names), the `QTensor`
container, `QuantLinear` / `QuantEmbedding` / `FP8Linear` / `W8A8Linear` shells, the
block-by-block driver `quantize_model`, checkpoint I/O (`save_quantized` / `load_quantized`),
the `Calibrator` context manager (you write its hook) and the evaluation helpers. You write
the numerics: §1 the grids (including the e2m1 block-scaled ones), §2 RTN, §3 the Hessian
hook and GPTQ, §4 AWQ, §5 FP8 activations and the FP8 Linear, §6 SmoothQuant and int8
activation quantization, §8 KV quantization, §9 the straight-through estimator, §10 the kernel.

**Workflow.** Read the section, open the functions it names in `quant/skeleton.py`. Each stub
has a docstring that is the spec (arguments with shapes, return value, pitfalls the tests
catch) and a `# TODO` block listing the steps the reference takes and the grader command.
Implement, run the `-k` filter, repeat. Each section ends with a *Notice*: the researcher's
takeaway. Written parts of a problem go in a notebook or text file of your own; the answers
are in Appendix D, so check yourself only after writing.

**Notation.** $W \in \mathbb{R}^{N \times K}$ is a weight matrix with $N$ output rows and
$K$ input columns (PyTorch's `(out_features, in_features)`); $w$ is one weight, $u$ its
integer code, $s > 0$ a scale, $z$ a zero point, $b$ the bit width, $g$ the group size (number
of consecutive input columns sharing one $(s, z)$), $G = \lceil K / g \rceil$ the number of
groups per row. $X \in \mathbb{R}^{n \times K}$ holds $n$ calibration input rows; a Linear
computes $X W^{\top}$. $\hat W$ is a dequantized weight, $\operatorname{amax}$ the largest
absolute value of a group, $\operatorname{sg}(\cdot)$ the stop-gradient. For the KV cache $L$
is the number of layers, $H_{kv}$ the number of KV heads and $d_h$ the head width.

**Byte accounting used throughout.** The TinyStories model has 22.7M parameters: 12.5M in the
four Transformer blocks, 5.1M in the embeddings and 5.1M in `lm_head`. In fp16 that is 45.4 MB.
"Block weights" below means the attention and FFN matrices, the part the main weight format
applies to; embeddings and `lm_head` are quantized to int8 in every released model (per-row for
the lookup table, with the same method as the blocks for the head), which is what llama.cpp's
`Q4_K_M` does for `output.weight` and roughly what GPTQ and AWQ releases do when they do not
leave the head in fp16. A 4-bit group-wise weight costs $4 + 32/g + 8/g$ bits (code, fp32 scale,
uint8 zero point): 4.31 bits at `g128`, 5.25 at `g32`; MXFP4 is 4.25 (an 8-bit scale per 32)
and NVFP4 4.5 (an 8-bit scale per 16) in their native layouts, which is what the bytes column
counts for them (eq. 5 and Problem (formats) part (b)).

---

## §1 Number formats

**Background.** A quantized weight is a small integer $u$ plus a few floats that turn it back
into a real number. Quantization and dequantization are

$$
u = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right) + z,\; 0,\; 2^{b} - 1\right),
\qquad
\hat w = (u - z)\, s ,
\tag{1}
$$

and the rounding error $|\hat w - w| \le s / 2$ for every weight inside the range. The **scale**
$s$ and **zero point** $z$ are shared by a group of weights; the choice of group is the whole
design space (Figure 1). *Per-tensor*: one $(s, z)$ for the matrix. *Per-channel*: one per
output row (every weight that feeds one output unit). *Group-wise*: one per $g$ consecutive
input columns of a row, $g = 32 \dots 128$, the choice of every modern 4-bit format (GPTQ
`g128`, AWQ `g128`, llama.cpp `Q4_0` has `g32`). Smaller groups track local magnitude better
and cost more bits for scales. **Symmetric** grids fix the zero point at the middle of the grid
and set the scale from the largest magnitude; **asymmetric** grids use the min–max range with
an integer zero point, so a one-sided group does not waste half its levels:

$$
\begin{aligned}
\text{symmetric:}\quad & s = \frac{\operatorname{amax}}{2^{b-1} - 1},\; z = 2^{b-1}; \\
\text{asymmetric:}\quad & s = \frac{\max w - \min w}{2^{b} - 1},\; z = \operatorname{round}\!\left(-\frac{\min w}{s}\right),
\end{aligned}
\tag{2}
$$

with the asymmetric range widened to contain 0 so that a zero weight is always representable.
At 8 bits nobody bothers (symmetric); at 4 bits everybody uses asymmetric (GPTQ `sym=False`,
AWQ, `Q4_1` / `Q4_K`). Under the usual model of a rounding error uniform on $[-s/2, s/2]$ the
mean squared error per weight is

$$
\mathbb{E}\big[(\hat w - w)^2\big] = \frac{s^{2}}{12},
\qquad\text{so for symmetric int4}\quad \frac{s^{2}}{12} = \frac{\operatorname{amax}^{2}}{12 \cdot 7^{2}} = \frac{\operatorname{amax}^{2}}{588},
\tag{3}
$$

which is why a single large weight in a group hurts all of its neighbours (Problem (awq) part
(b)) and why group size matters so much at 4 bits [20].

Three floating-point grids matter too. **fp8** [8] (`e4m3` with 3 mantissa bits, range ±448;
`e5m2` with 2 and a wider range) has a *relative* error that is the same at every magnitude,

$$
s = \frac{\operatorname{amax}}{448},
\qquad
\frac{|\hat w - w|}{|w|} \le 2^{-(m+1)} = 2^{-4}\ \text{for e4m3 (normal range)},
\tag{4}
$$

so it needs only a coarse per-tensor or per-channel scale and no zero point; it is the format
of §5 and of the KV cache in §8. **e2m1** (4 bits: sign, 2 exponent bits, 1 mantissa bit;
magnitudes $\{0, \tfrac12, 1, 1\tfrac12, 2, 3, 4, 6\}$) is the element of the two
**block-scaled** formats that Blackwell tensor cores read natively: **MXFP4** (OCP
Microscaling, 2023 [9]) shares one `e8m0` scale, a pure power of two, per block of 32, and
**NVFP4** (NVIDIA, 2025 [11]) shares one `e4m3` scale per block of 16 under a per-tensor fp32
scale. Their codes are nibbles like int4's; what differs is the grid (8 magnitudes instead of
16 levels, denser near zero) and the scale (8 bits, applied inside the matrix-multiply
instruction). §7 measures them. **NF4** [7] (bitsandbytes, the QLoRA paper) places its 16
levels at the quantiles of a Gaussian, because trained weights are close to Gaussian within a
block; it is the storage format QLoRA fine-tunes on top of (§9).

The bits a weight costs on disk follow from the group layout (Figure 1, right):

$$
\begin{aligned}
\text{bits per weight} &= b + \frac{\text{bits}(s) + \text{bits}(z)}{g}
\;=\; 4 + \frac{32 + 8}{g}\ \text{(int4 here)}, \\
&\phantom{=}\; 4 + \frac{8}{32} = 4.25\ \text{(MXFP4)},
\qquad
4 + \frac{8}{16} = 4.5\ \text{(NVFP4)} .
\end{aligned}
\tag{5}
$$

The block-float scales are defined by their specs. MXFP4's is the largest power of two that
keeps the block inside the e2m1 range; NVFP4's is a real number rounded to e4m3 under a
per-tensor fp32 scale chosen so the largest block scale lands exactly on e4m3's maximum:

$$
s_{\text{MX}} = 2^{\lfloor \log_2 \operatorname{amax} \rfloor - 2},
\qquad
s_{t} = \frac{\operatorname{amax}_{W}}{448 \cdot 6},
\qquad
s_{\text{NV}} = \operatorname{e4m3}\!\left(\frac{\operatorname{amax}}{6\, s_{t}}\right) s_{t} .
\tag{6}
$$

Because $s_{\text{MX}}$ is a power of two, $\operatorname{amax} / s_{\text{MX}} \in [4, 8)$ and
the top of that range saturates at 6 (Figure 2, Problem (mx)).

![Figure 2](results/fig_block_floats.png)

*Figure 2. MXFP4 and NVFP4 store the same 4-bit e2m1 codes and differ only in the block
scale: one e8m0 byte per 32 weights (a power of two) against one e4m3 byte per 16 weights
under an fp32 tensor scale. Panel (b) puts the e2m1 magnitudes next to the int4 levels; panel
(c) shows a block whose maximum is $7 \cdot 2^{k}$: the MX scale clips it to 6, the NV scale
puts it on the grid.*

**Spec.** `QuantFormat(kind, bits, group_size, symmetric)` and `parse_format("int4-g128")` are
given. Implement `quant_params(w, fmt, tensor_amax=None) → (scale, zero)` of shape `(R, G)`
(`R = N` rows, or 1 for per-tensor; `G` groups, the last one possibly shorter): eq. 2 for ints,
`amax / 448` for fp8, `amax` for NF4, and eq. 6 for MXFP4 and NVFP4 (the `tensor_amax`
argument lets GPTQ use the original matrix's maximum). `encode(w, scale, zero, fmt)` to
integer codes (int32), fp8 values, NF4 grid indices, or e2m1 codes (`sign << 3 | index` of the
nearest magnitude in `E2M1_GRID`, saturating at 6, exact ties to the even index as hardware
RNE does), `decode(codes, scale, zero, fmt)` back to floats (eq. 1), `pack_4bit` /
`unpack_4bit` (two codes per byte, even column low nibble), `quantize_tensor` (params →
encode → pack into a `QTensor`) and `fake_quant` (the dequantized weight the model will see).
Scales must stay strictly positive.

> **Problem (formats): Number formats and their grids (3 + 2 points)**
>
> (a) Implement `quant_params`, `encode`, `decode`, `pack_4bit`, `unpack_4bit`,
> `quantize_tensor` and `fake_quant` (3 points). **Deliverable:** code in
> `nano_everything/quant/skeleton.py` passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k formats
> ```
> `test_formats_int_roundtrip_error_is_within_half_a_step` checks that every weight lands on
> its nearest grid point (error at most half a step) and that re-quantizing a dequantized
> tensor is a fixed point (to 1e-5); the asymmetric test checks that a positive-only group
> uses all 16 levels while the symmetric grid leaves half of them empty; the group test
> checks that the 80-column case gets a third, 16-wide group; the fp8 test checks that the
> error follows the mantissa (2⁻⁴ relative for e4m3, 2⁻³ for e5m2); the NF4 test checks that
> NF4 beats symmetric int4 on Gaussian weights; `test_formats_e2m1_block_scaled_mxfp4_and_nvfp4`
> checks that a block whose maximum is $6 \cdot 2^{k}$ reproduces the e2m1 grid exactly at MXFP4
> scale $2^{k}$, that the seven midpoints round to even and 7.9 saturates to 6, that every MX scale is a power of two
> with $\operatorname{amax} / s \in [4, 8)$, that every NVFP4 block scale is an e4m3 value times
> the tensor scale, and that NVFP4's error is below MXFP4's on Gaussian weights.
>
> (b) *Written: bits per weight, as stored* (2 points). Using eq. 5, give the bits per weight of
> the following layouts, with the formula for each: (i) `int4-g128` and (ii) `int4-g32` as this
> module stores them (fp32 scale, uint8 zero); (iii) per-channel `int8` for a row of
> $K = 512$; (iv) MXFP4; (v) NVFP4 for a $512 \times 512$ matrix, including its fp32 tensor
> scale; (vi) `nf4-g64` as stored here (fp32 absmax plus the unused uint8 zero this implementation keeps)
> and as bitsandbytes stores it with double quantization (an 8-bit absmax per block of 64 under
> one fp32 per 256 blocks); (vii) a GPTQ release checkpoint at `g128` (fp16 scale, zero packed
> to 4 bits). **Deliverable:** a seven-row table (layout, formula, bits per weight to three
> significant figures) and one sentence on which of the rows the bytes column of §11 reports.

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

The reason to quantize weights at all is the decode step. At batch 1 every Linear is a
matrix-vector product whose time is the time to read its weight once from HBM, so with
$B_{\text{tok}}$ bytes of weights touched per token and memory bandwidth $\beta$,

$$
\text{tokens / s} \;\le\; \frac{\beta}{B_{\text{tok}}},
\qquad
B_{\text{tok}} = \sum_{\text{Linears}} \frac{\text{bits per weight} \cdot N K}{8} \;+\; \text{one embedding row},
\tag{7}
$$

and halving the bits per weight doubles the ceiling. The KV cache adds its own term at long
context (§8). Problem (rtn) part (b) works eq. 7 out at Llama-3-8B shapes.

**Spec.** `quantize_linear_rtn(lin, fmt)` returns a `QuantLinear` holding
`quantize_tensor(lin.weight, fmt)`. `QuantLinear.forward` is given: `F.linear(x,
dequantize(W))` on CPU, the §10 kernel on CUDA when enabled. `quantize_model(model, recipe,
calib_ids)` (given) walks the blocks and `lm_head`, replaces each Linear using the recipe's
method, and turns the embedding into an int8 `QuantEmbedding`; `save_quantized` /
`load_quantized` write and rebuild the packed model; `model_bytes` and `block_linear_bytes`
count what is stored; `weight_bytes_per_token` is eq. 7's $B_{\text{tok}}$.

> **Problem (rtn): Round-to-nearest and the bytes it buys (2 + 2 points)**
>
> (a) Implement `quantize_linear_rtn` (2 points). **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k test_rtn
> ```
> `test_rtn_quant_linear_matches_dequantized_matmul` checks the module against
> `F.linear(x, dequantize(W))` for int8, int4-g16, fp8 and nf4-g16;
> `test_rtn_int16_model_is_near_exact_and_int4_shrinks_bytes` quantizes the tiny model to 16
> bits (logits within 2e-3 of the original) and to `int4-g32` (block weights under 40% of
> fp16, whole model under 55%); `test_rtn_quant_embedding_rows` checks the given int8 per-row
> `QuantEmbedding` (half-step error, bytes); the round-trip test saves a GPTQ model and
> reloads it to identical logits.
>
> (b) *Written: model size and decode bandwidth at Llama-3-8B shapes* (2 points). Llama 3 8B
> [18] has $L = 32$ layers, $d_{\text{model}} = 4096$, $d_{\text{ff}} = 14336$ (SwiGLU: three
> FFN matrices), $H = 32$ query heads and $H_{kv} = 8$ KV heads of $d_h = 128$, a vocabulary of
> $128{,}256$ and an untied `lm_head`. Follow this module's policy: block Linears at the main
> format, `lm_head` int8 per-channel, embeddings int8 per row. (i) Count the block parameters
> per layer and in total, and the embedding and head parameters. (ii) Give the block-weight
> bytes and the whole-model bytes for bf16, int8 per-channel, `int4-g128`, MXFP4 and NVFP4
> (use eq. 5; ignore norms). (iii) Give the bytes a batch-1 decode step must read (eq. 7: all
> block weights, the head, one embedding row; ignore the KV cache) and the resulting tokens-per-
> second ceiling on an H200 at $\beta = 4.8$ TB/s, for each format, and the speed-up over bf16.
> **Deliverable:** two tables (parameters; bytes and tok/s per format) with the arithmetic,
> rounded to two or three significant figures, and one sentence on why NVFP4 is *slower* than
> MXFP4 in this accounting yet preferred in §7.

**Notice.** The int8 row of §11's table is the one every practitioner should memorise: at 8
bits, *round-to-nearest per channel is lossless* (Δ val loss +0.0002 on both models here) and
nothing fancier is worth its calibration run. The entire PTQ literature is about 4 bits and
below, where the step size is 16× larger and the error per weight is no longer small compared
with the weight itself. Keep this in mind when a paper reports int8 gains from a complicated
method: the baseline was mis-set.

---

## §3 GPTQ: compensate the rounding error with the Hessian

**Background.** RTN rounds each weight on its own. But a layer's job is to produce $X W^{\top}$
for the inputs $X$ it actually sees, and the error that matters is the layer output error,
whose Hessian with respect to one row $w \in \mathbb{R}^{K}$ of $W$ is the same for every row:

$$
E(\hat W) = \big\| X W^{\top} - X \hat W^{\top} \big\|_{F}^{2},
\qquad
H = \frac{\partial^{2} E}{\partial w\, \partial w^{\top}} = \frac{2}{n} X^{\top} X .
\tag{8}
$$

Optimal Brain Surgeon [3] and its quantization form OBQ [2] quantize one weight at a time and
update all remaining weights of the row to cancel the error through $H^{-1}$. Pushing weight
$q$ of a row onto the grid, $w_q \to \operatorname{q}(w_q)$, with the remaining weights free,
the optimal perturbation $\delta$ of the row and the error it leaves are

$$
\delta = -\,\frac{w_q - \operatorname{q}(w_q)}{[H^{-1}]_{qq}}\; H^{-1}_{:,\,q},
\qquad
\Delta E = \frac{\big(w_q - \operatorname{q}(w_q)\big)^{2}}{2\,[H^{-1}]_{qq}}
\tag{9}
$$

(Problem (gptq) part (b) derives it). GPTQ [1] made that run on billion-parameter matrices
with three tricks: quantize *columns* in a fixed order for all rows at once (so the per-row
$H^{-1}$ updates become one matrix operation), batch the updates lazily in blocks of 128
columns, and read the needed entries of the successive inverse Hessians from the upper
Cholesky factor $U$ of $H^{-1}$, which is numerically stable where the explicit inverses are
not. With $U$ in hand the update for column $i$ reads

$$
\text{err} = \frac{w_i - \operatorname{q}(w_i)}{U_{ii}},
\qquad
W_{:,\, i:} \;\leftarrow\; W_{:,\, i:} - \text{err} \otimes U_{i,\, i:} ,
\tag{10}
$$

which is eq. 9 restricted to the not-yet-quantized columns, for every row at once. A damping
term $\lambda = 0.01 \cdot \operatorname{mean}(\operatorname{diag} H)$ on the diagonal handles
near-singular Hessians; dead inputs (never active) get $H_{ii} = 1$ and $W_{:,i} = 0$.

**Spec.** `Calibrator._hook` accumulates, per hooked Linear, the running
$H = \tfrac{2}{n}\sum x x^{\top}$ of its inputs (plus $\max|x|$ and $\operatorname{mean}|x|$
per channel and a random sample of input rows for §4 and §6). `gptq_quantize(W, H, fmt,
blocksize=128, percdamp=0.01)` implements Algorithm 1 as spelled out in its docstring,
computing each scale group's parameters from the *error-compensated* columns when the column
loop reaches the group's first column, and returns a `QTensor`. `layer_output_error(X, W, Wq)`
is eq. 8's $E$ averaged over rows.

> **Problem (gptq): GPTQ and the calibration Hessian (4 + 2 points)**
>
> (a) Implement `Calibrator._hook`, `gptq_quantize` and `layer_output_error` (4 points).
> **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k "gptq or eval_calibrator"
> ```
> `test_eval_calibrator_hessian_and_samples` feeds two batches of 10 and 6 rows and requires
> $H = 2 X^{\top} X / 16$ exactly. At 16 bits GPTQ must reproduce the original weight to 1e-3
> (its compensation steps are then vanishingly small). At `int4-g32`, `int4-g16-sym`, `nvfp4`
> and `int8` the layer output error must be below RTN's, both on the calibration inputs and on
> a fresh sample from the same distribution, which is the point of carrying $H$ rather than
> the data (the `nvfp4` case shows the algorithm is grid-agnostic). The validity test plants a
> dead input column and requires zeros there, never NaN. The last test trains the tiny model
> for 60 steps so it has structure, then checks that the GPTQ `int4-g16` model beats the RTN
> one on held-out loss.
>
> (b) *Written: the OBS update, and why the column order is free* (2 points). A row
> $w \in \mathbb{R}^{K}$ has output error $E(\delta) = \tfrac12 \delta^{\top} H \delta$ for a
> perturbation $\delta$. Weight $q$ must move onto the grid: $e_q^{\top} \delta =
> \operatorname{q}(w_q) - w_q$. (i) Derive eq. 9 with a Lagrange multiplier (at most ten
> lines). (ii) OBQ picks, in every row, the $q$ with the smallest $\Delta E$ next. In two or
> three sentences, say why that order differs from row to row, why GPTQ therefore fixes one
> column order for all rows, and what the resulting cost is per matrix (in big-O of $K$ and
> $N$) compared with OBQ's. (iii) GPTQ's `act-order` option sorts the columns by decreasing
> $H_{ii}$ before the loop. In one sentence, say what that buys. **Deliverable:** the
> derivation and the two short answers.

**Notice.** GPTQ never changes the grid, only which grid point each weight lands on. Its
compensation is exact for the calibration *distribution* and only that, so the calibration set
is a hyperparameter: GPTQ-for-LLaMA used 128 random C4 windows, and the reference run uses 128
random 256-token training windows (`--n-calib`). On TinyStories at `int4-g128` GPTQ cuts the
loss penalty from +0.030 (RTN) to +0.017; on MXFP4, whose power-of-two scales round worst,
from +0.039 to +0.025. The gain grows with the error it is cancelling. Also notice what it
cannot fix: a weight whose group has one outlier gets a coarse scale no matter how the others
are rounded (eq. 3). That is §4's job.

---

## §4 AWQ: scale the salient channels before rounding

**Background.** Lin et al. [4] observed that a small fraction of weight *input channels*
(about 1%) carry most of a layer's output error, and that which channels these are is decided
by the **activations**, not the weights: a channel whose inputs are large magnifies its weights'
rounding error. Keeping those channels in fp16 works but is unfriendly to kernels. AWQ's trick
is mathematically free. For any positive diagonal $S = \operatorname{diag}(s)$,

$$
\begin{aligned}
W x &= (W S)\,(S^{-1} x),
\qquad
s_j = \frac{\big(\operatorname{mean}|x_j|\big)^{\alpha}}{\sqrt{\max_j s_j \cdot \min_j s_j}}, \\
\alpha^{\star} &= \arg\min_{\alpha \in \{0, \frac{1}{20}, \dots, 1\}} \sum_{\text{Linears}}
\big\| X W^{\top} - (X S^{-1})\, \operatorname{fq}(W S)^{\top} \big\|^{2} ,
\end{aligned}
\tag{11}
$$

so scaling input column $j$ of $W$ by $s_j > 1$ and the corresponding input by $1 / s_j$ leaves
the product unchanged while the quantization error of the salient columns shrinks, because
their rounding error is divided by $s_j$ on the way out (as long as the scaled column does not
become the new group maximum; Problem (awq) part (b)). The $1/s_j$ is folded into the previous
operation (the RMSNorm gain, or the output rows of the Linear that produced the input), so
inference costs nothing. $\alpha$ is found by the grid search in eq. 11 over the layer's output
error on calibration inputs; the paper's $\alpha$ is per block, ours is per scale group.

**Spec.** `scale_groups(model, layer)` (given) lists the four groups of a block, each with the
Linears that share an input and the op before them: `ln1 → {q, k, v}`, `v_proj →
output_proj` (attention is linear in V), `ln2 → {w1, w3}`, `w3 → w2` (the SwiGLU product is
linear in the `w3` branch). `fold_scales(group, s)` multiplies the input columns of every
Linear in the group by `s` and divides the previous op's output by `s`; the network function
must not change. `awq_search_scale(group, stats, fmt, n_grid=20)` runs eq. 11 on the sampled
inputs and returns the best `s` and `α`. `α = 0` is RTN, so the search cannot lose on the
calibration sample.

> **Problem (awq): Activation-aware scaling (3 + 1 points)**
>
> (a) Implement `fold_scales` and `awq_search_scale` (3 points). **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k awq
> ```
> `test_awq_fold_scales_leaves_the_network_function_unchanged` folds random scales into all
> four groups of both blocks and the head and demands identical logits to 1e-4. The search
> test plants four input channels 30× larger than the rest and checks that `α` lies on the
> grid and is positive, that the output error drops below RTN's, and that the four largest `s`
> are exactly those channels. The model-level test checks that `quantize_model(method="awq")`
> records an `α` per group and changes the norm gains.
>
> (b) *Written: why the salient column is decided by $x$, and what scaling costs* (1 point).
> Take a group of $g$ weights of one row, quantized symmetric int4 with eq. 2, and the uniform
> rounding model of eq. 3. (i) Write the expected contribution of input column $j$ to the
> layer's output error as a function of $\mathbb{E}[x_j^{2}]$ and $s$, and conclude which column
> dominates. (ii) Scale column $j$ by $s_j > 1$ and its input by $1/s_j$. Assuming the group's
> amax does not change, by what factor does column $j$'s contribution fall? (iii) If instead the
> scaled column becomes the new group maximum, $\operatorname{amax}' = s_j\, |w_j|$, by what
> factor does the error of *every other* column in the group grow? **Deliverable:** a
> derivation of at most eight lines ending in the two factors, and one sentence on why that
> trade-off is why $\alpha$ is searched rather than set to 1.

**Notice.** Two things. First, AWQ beats RTN on both models but loses to GPTQ at every bit
width here (`int4-g128`: +0.027 vs +0.017 on TinyStories; +0.026 vs +0.019 on OpenWebText).
That is the expected order for a small model with mild outliers: AWQ's advantage in the paper
comes from models whose activation outliers are extreme and from pairing the scaling with
grid-searched *clipping* of the weight range, which this module leaves out (Appendix B). The
two are also composable: scale with AWQ, then round with GPTQ. Second, look at the `α` values
the search picked, printed by `quantize`: 0.05–0.25 for the attention inputs and up to
0.65 for `w2`, whose input (the SwiGLU product) has the heaviest tails. `α` is a measurement of
how outlier-heavy a layer's input is, and the same number reappears in §6 as SmoothQuant's
migration strength.

---

## §5 FP8 W8A8: the serving default

**Background.** Hopper and Ada tensor cores multiply `e4m3` by `e4m3` at twice the fp16 rate
with fp32 accumulation, and `e4m3` keeps 3 mantissa bits at every magnitude: its rounding
error is *relative* (eq. 4, at most 2⁻⁴ of each value), not a fixed step. That one property
dissolves the activation problem §6 spends a section on. An outlier channel 50× larger than
the rest costs the small channels nothing, because every value is rounded against its own
exponent. So FP8 W8A8 needs no calibration, no smoothing and no zero points. With the weight
scale $s_w$ per output channel (or per tensor) computed once and the activation scale $s_x$
per token (or per tensor) computed on the fly,

$$
s_x = \frac{\max_k |x_k|}{448},
\qquad
y = \big(\operatorname{e4m3}(x / s_x)\big)\,\big(\operatorname{e4m3}(W / s_w)\big)^{\top} \cdot s_x\, s_w^{\top},
\tag{12}
$$

one GEMM takes both scale vectors. This is what vLLM does with `--quantization fp8` on
Hopper, what TensorRT-LLM's FP8 recipe does, and what the `-FP8` checkpoints on the Hub
(Llama-3.1-405B-FP8, DeepSeek-V3's released weights [17]) contain: `e4m3` weights plus scales.
Against int8 W8A8 the weights are no smaller and the GEMM no faster; what you buy is that it
works out of the box. What you pay is visible on the *weights*: at 8 bits, an integer grid has
7 bits of precision at the group's maximum while `e4m3` has 3 bits everywhere, so fp8
weight-only (§1) loses to int8 per-channel (+0.0017 vs +0.0002 nats on TinyStories). Integers
win on weights, floats win on activations, which is why the modern recipe is fp8 for W8A8
serving and int4 (with a float block scale, §7) for weight-only.

**Spec.** `quantize_activations_fp8(x, per_token)` returns `e4m3` codes and the fp32 scale
(one per row, or one for the tensor). `FP8Linear(weight, weight_scale, act_quant)` (shell
given) stores `e4m3` weights and per-channel or per-tensor scales; implement its `forward`
(eq. 12): quantize the incoming activations dynamically and call `fp8_matmul` (given:
`torch._scaled_mm` with row-wise scales on CUDA when `K` and `N` are multiples of 16, fp32
emulation of the same arithmetic otherwise), returning the input dtype. `quantize_model(
method="fp8")` swaps every Linear with no calibration pass; `weight_scale="per_tensor",
act_quant="per_tensor"` is the all-static-shaped variant that int8 cannot afford.

> **Problem (fp8): FP8 weights and activations (2 + 1 points)**
>
> (a) Implement `quantize_activations_fp8` and `FP8Linear.forward` (2 points). **Deliverable:**
> code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k fp8_w8a8
> ```
> `test_fp8_w8a8_activations_survive_outliers_without_smoothing` builds the §6 inputs (two
> channels 50× larger than the rest) and demands that, under one per-tensor scale, the error
> on the 62 ordinary channels is below a tenth of int8's, and that per-token `e4m3` error is
> within half an ulp of the 3-bit mantissa. The Linear test checks the module against the
> emulated math to 1e-4, against `torch._scaled_mm` when a GPU is present, and bounds the
> total-variation distance of the FP8 W8A8 model's next-token distributions with no
> calibration at all.
>
> (b) *Written: absolute versus relative error* (1 point). An activation row has 62 channels
> with root-mean-square magnitude 0.58 and two outlier channels of magnitude 50. Under one
> per-tensor scale, give (i) the int8 step and the root-mean-square error it puts on the 62
> ordinary channels (uniform rounding model, eq. 3), (ii) the root-mean-square *relative* error
> of e4m3 on any value in its normal range (eq. 4, again with a uniform model), the absolute
> error that implies on a channel of magnitude 0.58, and the ratio of the two mean squared
> errors, and (iii) the magnitude below which e4m3 values become subnormal under this scale
> (e4m3's smallest normal is $2^{-6}$). **Deliverable:** the four numbers with one line of
> arithmetic each and one sentence on what (iii) means for channels that are 1000× smaller
> than the outlier.

**Notice.** Read the W8A8 rows of §11's table side by side (TinyStories). Per-tensor int8
activations without smoothing: **+0.34** nats. Per-tensor `e4m3` weights *and* activations,
without smoothing: **+0.0054**. Per-token `e4m3`: **+0.0045**, against +0.0017 for fp8
weights alone, so quantizing every activation to 3 mantissa bits costs about 0.003 nats, a
sixth of int4-g128 GPTQ's gap; per tensor the activations cost 0.004 (+0.0054 against
+0.0017) where one int8 grid per tensor costs 0.34, about a ninetieth. That is the entire
reason the industry moved: SmoothQuant is a repair for a grid that cannot
represent outliers, and a floating grid does not need the repair. The cost shows up in
agreement rather than loss: a third of the greedy continuations stay identical to fp16 (0.34)
against 0.78 for int8 weight-only and 0.53 for smoothed int8 W8A8, because the activation
rounding perturbs every logit a little, and §11 (d) explains why greedy decoding amplifies
that. Per-tensor is as good as per-token here, which is what makes *static* FP8 activation
scales (TensorRT-LLM's choice; one calibration pass for `amax`) viable where static int8
never was. DeepSeek-V3 went one step further and *trained* in `e4m3` with 1×128 activation
tiles and 128×128 weight blocks (Appendix A); that is the same format with finer scale
granularity, chosen so that one block's outlier cannot flatten a whole row.

---

## §6 SmoothQuant and int8 W8A8: quantizing the activations too

**Background.** Int8 tensor cores exist on every GPU since Turing, including the Ampere
fleet that has no fp8; **int8 W8A8** is what runs there, and it is the format where the
activation problem is sharpest. Weights are easy (§2). Activations are not: LLM activations
have a few **outlier channels** 10–100× larger than the rest (LLM.int8 [6]), and they must be
quantized *on the fly*, so there is no time for GPTQ. A single scale for the whole activation
tensor (per-tensor) lets the outliers set the step and crushes everything else; a scale per
token (per-token dynamic) helps, but the outlier channels are the same in every token, so it
only partly helps. SmoothQuant [5] uses the identity of eq. 11 in the other direction: divide
activation channel $j$ by $s_j$ and multiply the weight column by $s_j$, with

$$
s_j = \frac{\big(\max |X_{:,j}|\big)^{\alpha}}{\big(\max_i |W_{ij}|\big)^{1-\alpha}},
\qquad \alpha = 0.5 ,
\tag{13}
$$

splitting the difficulty evenly. The outliers migrate from the activations, where they are
hard, into the weights, where they are easy. The $1/s$ is folded into the previous op exactly
as in §4, and the Linear then runs as an integer matmul with the scales applied afterwards:

$$
s_x = \frac{\max_k |x_k|}{127},\qquad
s_w = \frac{\max_k |W_{n k}|}{127},\qquad
y = \big(x_q\, W_q^{\top}\big) \cdot s_x\, s_w^{\top},
\quad x_q, W_q \in \{-128, \dots, 127\} .
\tag{14}
$$

**Spec.** `smooth_scale(act_absmax, weights, alpha)` is eq. 13 with the weight maximum taken
over every Linear sharing the input. `quantize_activations_int8(x, per_token)` returns
symmetric int8 codes and a scale per row (or one scale for the tensor). `W8A8Linear.forward`
(eq. 14) quantizes the incoming activations dynamically, multiplies int8 by int8 with exact
int32 accumulation (`int8_matmul`, given: `torch._int_mm` on CUDA, float64 emulation
elsewhere) and rescales by $s_x s_w$. The `"smooth"` method of `quantize_model` folds the scales
per group and swaps in `W8A8Linear`; `act_quant="per_tensor"` and `smooth_alpha=0` give the
ablations.

> **Problem (smoothquant): Migrating the outliers (3 points)**
>
> (a) Implement `smooth_scale`, `quantize_activations_int8` and `W8A8Linear.forward`
> (3 points). **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k smoothquant
> ```
> `test_smoothquant_scale_formula` checks eq. 13 on a three-channel example at
> $\alpha \in \{0, 0.5, 1\}$.
> `test_smoothquant_per_tensor_activation_quant_fails_on_outliers_and_smoothing_rescues_it`
> builds inputs with two channels 50× larger than the rest: per-tensor int8 error must be more
> than 3× per-token's, and after smoothing the per-tensor W8A8 output error must fall below a
> fifth of the unsmoothed one. The Linear test compares against eq. 14 to 1e-4 in both
> activation modes; the model-level test bounds the total-variation distance of the W8A8
> next-token distributions from the fp model.

**Notice.** The ablation in §11's table is the whole argument in three rows. TinyStories,
val loss: per-tensor activations without smoothing **+0.341**; per-tensor with smoothing
+0.029; per-token with smoothing **+0.0015**. OpenWebText: +0.330, +0.037, +0.0017. Per-tensor
static activation scales are what int8 tensor-core kernels want (one multiply at the end), and
without smoothing they are unusable; with smoothing they are a 4-bit-weight-sized loss; and
per-token dynamic scaling, which costs an `amax` per row inside the kernel, makes W8A8 nearly
free. That is why SmoothQuant's `α` is a required ingredient of every *int8* W8A8 deployment
and why FP8 W8A8 (§5), whose floating-point grid does not care about outliers, has replaced
it wherever the hardware supports it (Appendix A). Figure 4 shows the per-channel maxima
before and after smoothing. On these small models the outliers are mild (the largest channel
is 4× the median on TinyStories, 11× on OpenWebText, against the 60–100× of a 7B model) and
smoothing moves them only partway (to 3–4× and 8×); the per-tensor rows still lose a third of
a nat without it, which is the point: one int8 grid per tensor has no room for *any* channel
that is several times the typical one.

![Figure 4](results/activation_outliers_tinystories.png)

*Figure 4. Per-channel activation maxima at the inputs of block 2's Linears on TinyStories,
before and after SmoothQuant's migration (from the `outliers` command of the reference run).
The outliers here are mild, a few times the median, and smoothing flattens them only
partway; one per-tensor int8 grid still cannot hold them (§11, the W8A8 rows).*

---

## §7 Block-scaled 4-bit floats: MXFP4 and NVFP4

**Background.** The 4-bit formats of 2025 are floating point. OpenAI shipped gpt-oss-120b and
-20b (August 2025) [10] with their MoE weights in **MXFP4**, and NVIDIA's Blackwell tensor
cores read **MXFP4** and **NVFP4** natively at twice the fp8 rate. The element is `e2m1` (§1):
eight magnitudes $\{0, \tfrac12, 1, 1\tfrac12, 2, 3, 4, 6\}$ and a sign, so 15 distinct values
against int4's 16, but spaced like a Gaussian's quantiles (dense near zero, sparse at the
tails), the same argument as NF4 made in hardware. The scale is the difference between the two
(eq. 6, Figure 2). MXFP4 (OCP Microscaling spec [9]) shares one **e8m0** scale, a pure power
of two, per block of 32: free to apply (an exponent add) but it cannot place the block's
maximum at 6; $\operatorname{amax} / s$ lands anywhere in $[4, 8)$, so a block whose maximum
falls in $(6, 8) \cdot s$ saturates its top values and a block at $4 \cdot s$ uses only two
thirds of the grid. NVFP4 [11] shares one **e4m3** scale per block of 16 under a per-tensor
fp32 scale: the block maximum maps to 6 exactly (up to e4m3's 3 bits), and the half-size block
tracks local magnitude twice as closely, for 0.25 bit more per weight. Both put the scale into
the matrix-multiply instruction's operands, so dequantization costs nothing, which is what a
group-wise int4 needs a Marlin-class kernel (§10) to approximate. The reference runs were made
on a Hopper GPU, which runs neither; the module simulates both bit-faithfully (quantize, then
dequantize to fp16) to measure *quality*. The speed claim needs Blackwell.

**Spec.** Everything is in §1: `parse_format("mxfp4")` / `("nvfp4")` (given; fixed blocks of
32 and 16), `quant_params` (the e8m0 and two-level e4m3 scales of eq. 6), `encode` / `decode`
(e2m1 codes). Because the formats live behind `QuantFormat`, RTN, GPTQ (`tensor_amax` from the
original matrix), the checkpoint format, `play` and the engine all work unchanged; the sweep
runs both with RTN and GPTQ. Nothing new to implement; the problem is the measurement and one
derivation.

> **Problem (mx): Block-scaled floats, measured and derived (0 + 1 points)**
>
> (a) *Written: what a power-of-two scale costs* (1 point). (i) From eq. 6, show that
> $\operatorname{amax} / s_{\text{MX}} \in [4, 8)$ for every block. (ii) A block has
> $\operatorname{amax} = 7 \cdot 2^{k}$. Give $s_{\text{MX}}$, the value the block maximum is
> stored as, and its error as a fraction of $\operatorname{amax}$; then give the same for
> NVFP4, assuming the e4m3 rounding of the block scale is the only error (eq. 4). (iii) If the
> fractional part of $\log_2 \operatorname{amax}$ is uniformly distributed over blocks, what
> fraction of MXFP4 blocks have their maximum clipped? **Deliverable:** a derivation of at most
> eight lines and the three numbers. The code part of this section is graded by `-k mxfp4`
> inside Problem (formats); the measurement is paragraph (e) of Problem (experiments).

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
online and cheap. The standard choice is one scale per (token, head) over the $d_h$ dimension,
in int8 or fp8,

$$
\begin{aligned}
s_{t,h} &= \frac{\max_{d} |k_{t,h,d}|}{q_{\max}},
\qquad q_{\max} = 127\ (\text{int8}),\; 7\ (\text{int4}),\; 448\ (\text{fp8 e4m3}), \\
\text{bytes / token} &= 2 L H_{kv} \Big( d_h \tfrac{b}{8} + 4 \Big),
\end{aligned}
\tag{15}
$$

where the $+4$ is the fp32 scale per (token, head). vLLM's `--kv-cache-dtype fp8` uses a
static per-layer scale instead. KIVI [12] showed that K should be quantized per *channel* and V
per token at 2 bits because K's outliers live in fixed channels. Module 1's `KVPool` already
implements the fp8 per-(token, head) scheme; this section measures what it and its int8 / int4
siblings cost, by position in the context.

**Spec.** `quantize_kv(x, fmt)` on `(…, H, d)` returns codes and a scale per `(…, head)` by
eq. 15 (bit-identical to `engine_reference.KVPool._quantize` for fp8; the test imports it).
`forward_with_kv_quant(model, ids, kv_fmt, k_fmt=None)` re-implements the base forward over
the model's sub-modules (the way the engine does) and passes K (after RoPE, as engines cache
it) and V through quantize → dequantize before attention; with `kv_fmt=None` it equals
`model(ids)`.

> **Problem (kv_cache): Quantizing what the engine caches (2 + 1 points)**
>
> (a) Implement `quantize_kv` and `forward_with_kv_quant` (2 points). **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k kv
> ```
> `test_kv_quantize_roundtrip_bounds_and_shapes` checks the scale shape `(…, H)`, the
> half-step error bound for int8 and int4 and the relative bound for fp8;
> `test_kv_fp8_matches_module_1_kv_pool` requires the fp8 codes to equal Module 1's
> `KVPool._quantize` byte for byte; the forward test requires equality with `model(ids)` to
> 1e-4 when nothing is quantized, the error ordering int8 < fp8 < int4, and a smaller error
> when only K is quantized than when both are.
>
> (b) *Written: cache bytes at Llama-3-8B shapes* (1 point). With $L = 32$, $H_{kv} = 8$,
> $d_h = 128$, give the KV-cache bytes per token for bf16, for int8 and fp8 with one fp32 scale
> per (token, head) (eq. 15), and for int4 packed two per byte with the same scales; then the
> cache for one 8,192-token and one 131,072-token sequence in each case, and how the 131k bf16
> cache compares with the int4-g128 weights of Problem (rtn) part (b). **Deliverable:** a
> three-row table (format, bytes per token, bytes at 8k, bytes at 128k) and one sentence.

**Notice.** TinyStories, val loss: fp16 KV 1.2747; int8 1.2748; fp8 e4m3 1.2759; fp8 e5m2
1.2798; int4 1.2998. Keys matter more than values: int4 on K alone costs +0.021, on V alone
+0.004 (`modules/16_quant/results.md`), which is KIVI's observation and the reason K gets the
finer treatment in every mixed scheme. The error is *not* larger at late positions (Figure 5):
a quantized cache perturbs every key by the same relative amount, and attention over more keys
averages it out as much as it compounds it. For the RL practitioner the number to carry is the
fp8 one: +0.0012 nats is the size of the logprob mismatch you introduce between an fp16 trainer
and an fp8-KV inference engine before any kernel or batching difference, and it is the same
per-token, per-head scheme Module 1's §11 test bounds in total-variation distance.

![Figure 5](results/kv_loss_by_position_tinystories.png)

*Figure 5. Validation NLL by position in the 256-token window on TinyStories for the fp16,
int8, fp8 and int4 KV cache (reference run). The curves are parallel: the quantization
penalty is a constant offset, not something that grows with the number of cached tokens.*

---

## §9 Quantization-aware training (short)

**Background.** PTQ leaves a gap (+0.017 at `int4-g128` with GPTQ). QAT closes part of it by
training *through* the quantizer: the forward pass uses the quantized weight, the backward
pass pretends the rounding was the identity, the **straight-through estimator** [13] (Jacob
et al. [14] for int8 CNNs; LLM-QAT [15] for LLMs),

$$
\tilde w = w + \operatorname{sg}\big(\operatorname{fq}(w) - w\big),
\qquad
\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \tilde w},
\tag{16}
$$

which in code is one line: `w + (fake_quant(w) − w).detach()`. The scale is recomputed from
the current weights every step, so weights can migrate across grid boundaries. QAT is current
practice again: Google released Gemma 3 in QAT int4 checkpoints (2025) [19] trained this way
for a few thousand steps from the bf16 model, and Meta's Llama 3.2 1B / 3B quantized releases
come as "QLoRA" (QAT with LoRA adapters) and "SpinQuant" [23] (post-training, with learned
rotations). QLoRA [7] is the
cheaper cousin and the reason NF4 exists: freeze the base in NF4 (here: the `int4-g128` GPTQ
model, or `nf4-g64`), train fp16 low-rank adapters next to it, and keep them unmerged at
inference,

$$
y = \hat W x + \frac{\alpha}{r}\, B\, (A x),
\qquad A \in \mathbb{R}^{r \times K},\; B \in \mathbb{R}^{N \times r},\; B_0 = 0 .
\tag{17}
$$

**Spec.** `FakeQuantLinear.quantized_weight` is eq. 16; `export_fake_quant` turns the
trained module into a `QuantLinear` with identical outputs (same `quant_params`, so the codes
are exactly those the forward used). `prepare_qat(model, fmt, init_from=ptq_model)` (given)
starts QAT from the dequantized GPTQ weights; `LoRAQuantLinear.forward` is eq. 17 on top of the
frozen quantized Linear, with $B = 0$ at init so training starts exactly at the quantized model.

> **Problem (qat): Training through the quantizer (2 points)**
>
> (a) Implement `FakeQuantLinear.quantized_weight`, `export_fake_quant` and
> `LoRAQuantLinear.forward` (2 points). **Deliverable:** code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k qat
> ```
> The STE test checks the forward uses the quantized weight and the backward delivers the
> gradient a plain Linear evaluated at that quantized weight would get; the export test
> demands identical logits before and after packing; the LoRA test demands that the wrapped
> model starts exactly at the quantized one and that only adapter (and norm) parameters are
> trainable.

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
| QLoRA r=16 (618k fp32 adapter params) on the frozen GPTQ model | 1.2921 | **1.2862** | +0.0116 |
| fp32 control: same 400 steps, no quantization | 1.2747 | 1.2743 | −0.0004 |
| fp32 control, then RTN int4-g128 | – | 1.3038 | +0.0291 |

![Figure 6](results/qat_tinystories.png)

*Figure 6. Validation loss over the 400 QAT steps (reference run): the fake-quantized model
falls from the GPTQ starting point while the fp32 control stays flat, so the gain is the
quantizer being trained around, not extra data.*

**Notice.** QAT closes 20% of the gap and QLoRA 33%, in a minute each, while the fp32 control
gains nothing (the base model is converged at this learning rate), so the gain is the
quantizer being trained around, not extra data. The curve (Figure 6) is still falling at step
400; LLM-QAT and the QLoRA paper train for orders of magnitude longer. Note that QAT starts
*above* the GPTQ model it was initialised from (1.2928 vs 1.2921): the first forward re-rounds
the GPTQ weights with fresh RTN scales, so the compensation GPTQ computed is partly undone
before training recovers it. The RTN gap is 0.030, GPTQ's is 0.017, QAT reaches 0.014 and
QLoRA 0.012; the ranking "RTN < GPTQ < QAT < QLoRA ≪ fp16" at this budget is the one you
should expect, and the reason the QLoRA number is the best is that its adapters are *not*
quantized: the model has 618k more fp32 parameters than the others. The handout's table lists
them separately for that reason.

---

## §10 A Triton W4A16 kernel: dequantize inside the matmul

**Background.** `QuantLinear` so far dequantizes the whole weight to fp16 and then calls the
fp16 GEMM, which reads the 4-bit codes, writes 16-bit weights, and reads them again: three
passes where decode wants one. At batch 1 a Linear is a matrix-vector product and its time is
the time to read the weight once from HBM (Module 1, §9; eq. 7); a 4-bit weight is a quarter
of the bytes, so the ideal W4A16 GEMV is close to 4× faster than fp16. The kernel that gets
there reads the packed bytes, splits nibbles, applies the group's scale and zero point in
registers, and multiplies with the fp16 activation tile without ever materialising the fp16
weight (Figure 3). Per output $n$ and scale group $\mathcal{G}$ of 128 columns, the zero point
factors out of the sum,

$$
y_n = \sum_{\mathcal{G}} s_{n,\mathcal{G}} \Big( \sum_{k \in \mathcal{G}} u_{n k}\, x_k \;-\; z_{n,\mathcal{G}} \sum_{k \in \mathcal{G}} x_k \Big),
\tag{18}
$$

so it costs one multiply per row and group, not one per weight. That is the structure of
exllama's and Marlin's kernels [16] and of llama.cpp's `mul_mat_vec_q`.

![Figure 3](results/fig_w4a16_dataflow.png)

*Figure 3. Data flow of the W4A16 kernel. Each program owns a tile of output columns and a
slice of the K axis; per scale group it loads one packed uint8 tile, one scale and one zero
per row and two activation tiles, splits the nibbles, dequantizes in registers and feeds two
`tl.dot` products. Partial sums per K-split go to a small fp32 buffer that the launcher adds
up, so the result is deterministic. The fp16 weight never exists.*

**Spec.** Two Triton kernels behind one launcher. `_w4a16_gemv_kernel` is the batch-1 case:
one program per `(BLOCK_N = 128 output columns, K-split)`; for each 128-column group in its
slice load the packed `(128, 64)` uint8 tile, split the nibbles into the even and odd `k`
weights, and accumulate eq. 18 with plain `tl.sum` reductions. `_w4a16_kernel` is the
small-batch case: one program per `(BLOCK_N, BLOCK_M rows, K-split)`, same nibble split, but
the dequantized tiles feed two `tl.dot` products against the even and odd columns of the
activation tile. Both write their K-split's partial sums to `y[split]`; the launcher
`w4a16_linear` (given) picks the split so the grid has about 512 programs, sums the partials
(deterministic, unlike `tl.atomic_add`), and `QuantLinear.forward` dispatches to it for packed
int4 weights with at most 64 rows on CUDA when `use_kernel` is set.

> **Problem (kernel): A W4A16 kernel and its roofline (3 + 1 points)**
>
> (a) Implement `_w4a16_gemv_kernel` and `_w4a16_kernel` (3 points; GPU only). **Deliverable:**
> code passing
> ```bash
> QUANT_IMPL=skeleton python -m pytest modules/16_quant/test_quant.py -k kernel
> ```
> Checked against `x @ dequantize(W)ᵀ` for $M \in \{1, 5, 16, 33\}$ (so both kernels),
> $g \in \{32, 128\}$, symmetric and asymmetric, including $K = 1344$ whose last group is
> half-width; the second test checks that `QuantLinear(use_kernel=True)` takes the kernel path
> for 3 rows and falls back to dequantize-then-matmul for 200.
>
> (b) *Written: the kernel's roofline* (1 point). For a square $n = 16384$ weight at `int4-g128`
> (fp32 scale, uint8 zero per group), give (i) the bytes the fp16 GEMV reads and the bytes the
> kernel reads (codes, scales, zeros), and their ratio; (ii) the bandwidth the fp16 GEMV
> achieves in the reference measurement of 124.0 µs; (iii) the bandwidth the kernel would need
> to merely break even with the fp16 GEMV, and the time it would take at the fp16 GEMV's
> bandwidth; (iv) the ratio if the scales were fp16 and the zeros packed to 4 bits (the GPTQ
> release layout). **Deliverable:** the five numbers with the arithmetic, and a comparison with
> the measured 195.9 µs and 739 GB/s of the reference kernel.

**Notice.** Run `python -m nano_everything.quant.train bench`; it times each call inside a CUDA
graph so you see device time, not Python. The fp16 GEMV reaches 4.3 TB/s at n = 16384 (the
H200's HBM3e peak is 4.8), so cuBLAS *is* memory-bound and the only way to beat it is to read
fewer bytes. The reference kernel reads 3.7× fewer bytes (4-bit codes plus a scale and zero per
128 weights) and is nevertheless *slower*: 0.36–0.83× the speed of fp16 at batch 1, 0.33–0.50×
at 8 rows, pulling 740 GB/s of int4 at n = 16384 where it would need 1.2 TB/s just to break
even. It is compute-bound in the dequantization arithmetic: each weight costs a shift, a mask,
two int→float conversions and a multiply-add in fp32, and an un-tuned Triton reduction runs
those at about a tenth of the GPU's fp32 rate. Marlin reaches 3.87× of fp16 at batch 1 (the
ceiling once the group scales are counted, per its README) with
asynchronous copies, a weight layout permuted to match the tensor-core fragment order so the
nibble split is a single `lop3` and the dequantized fragment lands directly in a `mma`
register, and a careful split-K; those are engineering, not new ideas, but they are the
difference between a kernel that proves the structure and one you would ship. The
end-to-end number on the 4-layer model is the other lesson. In eager mode every format decodes
at 80–180 tok/s and the ordering is launch cost (a Linear here is a 512 × 512 or 1344 × 512
GEMV that cuBLAS finishes in 3 µs of device time, while the eager Triton path costs about 95 µs
of host time per call), so the eager column of §11 says nothing about formats. Under the
engine's CUDA graphs (Module 1, §10), which capture the quantized models unchanged, the device
time shows through (§11's table, TinyStories): fp16 1297 tok/s, int4 with the kernel 820–950
depending on group size and method, int8 (dequantize, then cuBLAS) 794, W8A8 532, NF4 680.
The kernel path is the fastest quantized format and still 30–40% behind fp16, for the reason
above; the dequantize-then-matmul formats pay an extra kernel and an
extra pass over the weight per Linear. A 45 MB model is nowhere near bandwidth-bound; the
bytes-per-token column of §11's table is what would set the rate at 7B scale.

![Figure 7](results/gemv_bandwidth.png)

*Figure 7. The W4A16 microbenchmark on one H200 (reference run, `bench`): device time per call
and achieved bandwidth for the fp16 GEMV, dequantize-then-GEMV and the Triton kernel, at
$n = 512 \dots 16384$ and $M \in \{1, 8\}$. cuBLAS saturates HBM; the kernel moves fewer bytes
but is bound by its dequantization arithmetic.*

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

> **Problem (experiments): The table (4 points)**
>
> Run `eval` for both models, `kv`, `qat` (both variants), `bench` and `outliers`, then
> `report`. **Deliverable:** your `modules/16_quant/results.md` with every row of the sweep for
> both models, and one paragraph each on: (a) RTN vs GPTQ vs AWQ at 8 and 4 bits, (b) what
> happened to int8 W8A8 without smoothing, why per-token saves it, and why FP8 W8A8 needs
> neither, (c) how the two models differ, (d) what greedy agreement tells you that the loss
> does not, (e) where MXFP4 and NVFP4 land between `int4-g128`, `int4-g32` and fp8, and why.
>
> ```bash
> python -m nano_everything.quant.train eval --model tinystories      # the sweep, ~10 min on one H200
> python -m nano_everything.quant.train eval --model owt
> python -m nano_everything.quant.train kv --model tinystories && python -m nano_everything.quant.train kv --model owt
> python -m nano_everything.quant.train bench && python -m nano_everything.quant.train outliers
> python -m nano_everything.quant.train report
> ```

**Results from the reference runs** (`modules/16_quant/results.md` has every row, both models, and
the figures; one H200, fixed 100-batch protocol, 128 calibration windows). Columns: Δ val loss
against fp16 (the fp16 row gives the absolute loss); greedy agreement as identical / prefix;
whole-model MB; decode tok/s under the engine's CUDA graphs. Each pair is TinyStories / OWT.

| format | method | Δ loss, TinyStories | identical / prefix, TS | Δ loss, OWT | identical / prefix, OWT | model MB (TS / OWT) | tok/s, CUDA graphs (TS / OWT) |
|---|---|---|---|---|---|---|---|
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

![Figure 8](results/loss_vs_format.png)

*Figure 8. Δ validation loss against fp16 by format and method on both models (reference run,
log scale). The 8-bit rows sit at the noise floor; GPTQ shifts every 4-bit format down; MXFP4
RTN is the worst 4-bit row and NVFP4 GPTQ the best at under 4.5 bits per weight.*

- (a) *RTN vs GPTQ vs AWQ.* At int8 all three are lossless (+0.0001 to +0.0002) and the
  calibration run buys nothing. At int4 GPTQ is best on both models and at both group sizes,
  cutting RTN's penalty by 30–40%; AWQ removes 2–11% of it. Group size is the other lever:
  `g32` RTN (+0.019) beats `g128` RTN (+0.030) and nearly matches `g128` GPTQ (+0.017) at a
  cost of one extra bit per weight; the two knobs trade bits for calibration compute. NF4 at `g64` lands between
  int4-g128 RTN and int4-g32 RTN, as its bit budget (4.6 bits) suggests. The QAT and QLoRA
  rows then show what 400 steps of training buy on top of GPTQ: another 20–33% of the gap.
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
  0.05–0.15 for OWT's attention inputs (that is, almost RTN), and on OWT AWQ at int4-g128 is
  no better than RTN on agreement. The literature's finding that larger models quantize *more*
  gracefully at the same bits is about parameter count; these two differ in vocabulary and
  data, not depth or width, so do not read the comparison as a scaling law.
- (d) *Agreement vs loss.* int8 changes the loss by +0.0002 and still rewrites the greedy
  continuation of one prompt in five; int4-g128 GPTQ at +0.017 rewrites seven in eight.
  Greedy decoding amplifies near-ties: a 0.001-nat shift of one logit flips a token and
  everything after it. The showcase (below) checks whether the *rewritten* stories are still
  well-formed, and they are at roughly the fp16 model's own rate (66–81% against 72%; the
  text checks catch the base model's repetition loops, which are not a quantization effect).
  So "identical output" is the wrong bar for a quantized model and the right one for an engine
  (Module 1): the former changes the distribution by a measured, small amount; the latter must
  not change it at all. The QAT and QLoRA rows make the same point from the other side: 400
  steps of fine-tuning recover a fifth to a third of the int4 loss gap, and leave agreement
  where it was, because the fine-tuned model is a slightly *different* good model rather than a
  closer copy of the fp16 one.
- (e) *MXFP4 and NVFP4.* Plain rounding is unkind to MXFP4: +0.039 / +0.037, worse than
  int4-g128 RTN (+0.030 / +0.027) at almost the same bytes, because its power-of-two scale
  leaves up to a third of each block's range unused (at $\operatorname{amax} / s = 4$) or
  saturates its top quarter (as $\operatorname{amax} / s \to 8$), and e2m1 has only 15 values. GPTQ repairs a quarter to a third of that (+0.025 / +0.028), which is how gpt-oss can ship in
  it: the format assumes a quantization-aware or error-compensating pipeline, not RTN. NVFP4
  is the better format on every row: RTN +0.024 / +0.022 (NF4's level, better than int4-g128
  RTN), GPTQ **+0.016 / +0.017**, the best 4-bit-class result after `int4-g32` GPTQ (+0.011 /
  +0.012, which spends 5.25 bits per weight against NVFP4's 4.5), and the highest greedy
  agreement of any 4-bit row on both models (0.28 identical, 0.49–0.50 prefix). Blocks of 16 with
  an e4m3 scale track local magnitude as well as `g32` does with an fp32 scale and a zero point,
  at 0.75 bit less. The tok/s column for the MX rows measures the simulation (a gather-based
  dequantizer) and says nothing about the formats; on Blackwell they run at twice the fp8 rate.
  The ordering the table gives, NVFP4 ≥ int4-g128 > MXFP4 at equal bytes with GPTQ, matches
  what NVIDIA and the gpt-oss release report at 100–1000× the scale.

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

The gallery is picked by `modules/16_quant/make_showcase.py`, not by hand: 32 prompts × 6
released models, greedy, 32 tokens; a continuation is *well-formed* when at least 95% of its
words occur in the TinyStories validation text and no word 3-gram repeats, and the headline
per model is the share of prompts whose 32 tokens are identical to fp16's. The selector keeps
prompts on which every model's text is well-formed: three where int4 GPTQ diverges earliest,
and three more (its first choice, prompts where all six quantized models are token-identical
to fp16, did not occur; "Once upon a time" comes closest with four of six). The per-format
agreement rates, every candidate's exact prefix length and the worst divergences verbatim are
in `modules/16_quant/results/showcase.md`.

---

## Appendix A: how this maps to the real system

Named systems: GPTQ (Frantar et al. 2022 [1]; `IST-DASLab/gptq`, AutoGPTQ / GPTQModel), AWQ
(Lin et al. 2023 [4]; `mit-han-lab/llm-awq`, AutoAWQ), SmoothQuant (Xiao et al. 2022 [5];
`mit-han-lab/smoothquant`), LLM.int8 and NF4 / QLoRA (Dettmers et al. 2022, 2023 [6, 7];
`bitsandbytes`), llama.cpp k-quants (`ggml-quants.c`), Marlin [16] / exllama W4A16 kernels,
vLLM and TensorRT-LLM FP8 serving, KIVI (Liu et al. 2024 [12]), LLM-QAT (Liu et al. 2023 [15]),
DeepSeek-V3 FP8 training [17]. Verdicts: SAME = the mechanism matches up to scale; SIMPLIFIED =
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
| §3 GPTQ | `gptq_quantize`: dead columns, 1% damping, Cholesky of `H⁻¹` (upper), blocks of 128, group parameters from the compensated columns | `gptq.py: GPTQ.fasterquant`, identical at `g128` (= its block size); when `g` is smaller than the block, `gptq.py` reads a group's parameters from `W`, compensated by earlier *blocks* only, where this module reads the columns compensated by every earlier column; plus `actorder` (quantize columns by decreasing `H_ii`, needs `g_idx`) and `static_groups` | SIMPLIFIED (no act-order; Appendix B) |
| §4 AWQ scale search | Per scale group: `s = mean\|x\|^α / √(max·min)`, `α` on a 21-point grid, loss = Σ over the group's Linears of the layer output error on sampled inputs; folded into RMSNorm gains or the previous Linear's rows | `awq/quantize/auto_scale.py`: same `s` and grid (`n_grid=20`); the loss is on the *block* output (`module2inspect`, e.g. the whole attention for qkv); `auto_clip.py` then grid-searches a per-channel clipping of `max\|w\|`; `scale_ln_fcs` / `scale_fc_fc` are the same folds | SIMPLIFIED (per-Linear loss, no clipping search) |
| §6 SmoothQuant | `smooth_scale`: `max\|x\|^α / max\|W\|^(1−α)`, `α = 0.5`, `max\|x\|` from calibration, folded as in §4 | `smoothquant/smooth.py: smooth_ln_fcs`, same formula and `α`; activation stats from 512 calibration samples (`calibration.py`) | SAME |
| §6 int8 W8A8 | `W8A8Linear`: per-channel int8 weights, dynamic per-token (or per-tensor) int8 activations, `torch._int_mm` | SmoothQuant's `W8A8Linear` (`fake_quant.py`) with the same `per_token` / `per_tensor` modes; TensorRT-LLM / vLLM int8 kernels use *static* per-tensor activation scales calibrated offline | SAME (dynamic); OMITTED (static calibrated activation scales) |
| §8 KV-cache quantization | Per-(token, head) int8 / int4 / fp8 scales on K after RoPE and on V; measured by fake quantization in a flat forward | Module 1's `KVPool(kv_dtype=fp8)` (bit-identical fp8 branch); vLLM `--kv-cache-dtype fp8` with *static per-layer* `k_scale, v_scale`; KIVI: per-channel K and per-token V at 2 bits, grouped, with a small fp16 residual window | SAME (Module 1 scheme); SIMPLIFIED (no per-channel K, no residual window) |
| §9 QAT | `FakeQuantLinear`: STE `w + (fq(w) − w).detach()`, scale recomputed each step, init from the GPTQ model, 400 steps, exported exactly | LLM-QAT: same STE on weights (and activations, KV) with data-free distillation from the fp model on 100k model-generated samples; `torchao` `Int4WeightOnlyQATQuantizer` recomputes scales per step the same way | SIMPLIFIED (weights only, no distillation, 2% of pretraining tokens) |
| §9 QLoRA | `LoRAQuantLinear`: frozen `QuantLinear` + `(α/r) B A x`, `B = 0` init, adapters fp32, unmerged | QLoRA: frozen NF4 base with double quantization, bf16 LoRA on every Linear, paged optimizers; adapters stay unmerged at inference or are merged into a dequantized copy | SAME (mechanism); SIMPLIFIED (int4-g128 GPTQ base instead of NF4; no paged optimizer) |
| §10 W4A16 kernel | Triton: nibble split, in-register dequant, `tl.dot` against even/odd activation columns, split-K with per-split partial sums; a separate GEMV kernel for batch 1 | Marlin (`vllm/.../marlin`): `cp.async` pipelining, a weight layout permuted to the `mma.sync` fragment order, split-K with a tiny reduction kernel, group scales reshuffled offline into the same order; exllama `q4_matmul`; llama.cpp `mul_mat_vec_q` (dp4a / int8 dot products) | SIMPLIFIED (same dataflow, none of the layout and pipelining work; §10 Notice quantifies the cost) |
| §11 evaluation | Fixed-batch val loss, bytes (actual storage), batch-1 decode tok/s through Module 1's engine, greedy 32-token agreement with fp16 on 32 prompts | Papers: WikiText-2 / C4 perplexity at 2048 context and downstream accuracy (`lm-eval-harness`); engines: throughput and latency under load | SIMPLIFIED (the agreement metric is this module's addition; see §11 (d)) |
| Inference integration | Module 1's `LLMEngine` serves the swapped model unchanged (it calls `layer.attn.q_proj(h)` etc.) | vLLM / SGLang select a quantization method per checkpoint (`quantization=` config), with fused kernels per format | SAME (by construction of Module 1) |
| FP8 training | none; everything here is post-training on an fp32 checkpoint | DeepSeek-V3 (2024): fp8 `e4m3` GEMMs for every Linear in the forward and backward passes, activations scaled per 1×128 tile and weights per 128×128 block (so one outlier cannot flatten a row or a column), fp32 accumulation promoted to CUDA cores every 128 elements, bf16 master weights and optimizer states; the released checkpoint is the same `e4m3` + block-scale layout | OMITTED (needs a training run; §5's per-token / per-channel scales are the serving-time coarse version of its tiles) |
| llama.cpp k-quants | none (`int4-g32` is the closest: fp32 scale + uint8 zero per 32) | `Q4_K_M` (`ggml-quants.c`): super-blocks of 256 with an fp16 scale and min, 6-bit sub-scales and sub-mins per 32, 4.5 bits per weight; `Q6_K` for `output.weight` and some `v` / `down` projections; importance-matrix (`imatrix`) weighting of the rounding, which is GPTQ-lite | OMITTED (a storage layout and a mixed-precision policy; the quantization mechanism is RTN with an importance weight) |
| Mixed precision per layer | one format for all block Linears | llama.cpp `Q4_K_M` (above); AutoGPTQ / vLLM `compressed-tensors` allow per-layer configs | OMITTED (a search problem on top of the mechanism) |
| 2-bit and vector quantization | 4 bits is the lowest format | QuIP# [21] (incoherence processing + lattice codebooks), AQLM [22] (additive multi-codebook), GPTQ at 2 bits with large calibration sets | OMITTED (different mechanism: codebooks, not scalar grids; nothing below 4 bits is deployed at scale) |

Where to read the real code, by section:

| Section | Code to read |
|---|---|
| §1 formats | `bitsandbytes/functional.py` (`create_normal_map`, `quantize_4bit`); llama.cpp `ggml-quants.c` (`quantize_row_q4_0`, `quantize_row_q4_K`) |
| §3 GPTQ | `IST-DASLab/gptq/gptq.py` (`add_batch`, `fasterquant`), `quant.py` (`Quantizer.find_params`) |
| §4 AWQ | `llm-awq/awq/quantize/auto_scale.py` (`auto_scale_block`, `_search_module_scale`, `apply_scale`), `auto_clip.py` |
| §5 FP8 W8A8 | `vllm/model_executor/layers/quantization/fp8.py` and `utils/w8a8_utils.py` (`apply_fp8_linear`, `per_token_group_quant_fp8`); PyTorch `torch._scaled_mm` |
| §6 SmoothQuant | `smoothquant/smooth.py`, `fake_quant.py` (`W8A8Linear`, `quantize_activation_per_token_absmax`) |
| §7 MXFP4 / NVFP4 | OCP Microscaling Formats Specification v1.0 (§5.3.3 FP4 and §5.4.1 E8M0 for the element and scale encodings; §6.3 for the scale rule of eq. 6: the largest power of two not above the block maximum, divided by the element type's largest power of two); `openai/gpt-oss` `gpt_oss/torch/weights.py` (MXFP4 unpacking); `torchao/prototype/mx_formats/mx_tensor.py` (`to_mx`), `nvfp4_tensor.py` |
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
  argument against them in one row (not part of the `eval` sweep; reproduce with
  `quantize --model tinystories --format int3-g128 --method rtn --eval`, which runs on a CPU).
- **Perplexity at 2048 context** on WikiText-2 with the OWT model (needs the §13 kernel from
  Module 1 or a lot of memory) to connect the numbers here to the ones in the papers.

## Appendix C: scoring

| Section | Code | Written | Total |
|---|---|---|---|
| §1 formats (incl. the §7 e2m1 test) | 3 | 2 (b) | 5 |
| §2 rtn | 2 | 2 (b) | 4 |
| §3 gptq | 4 | 2 (b) | 6 |
| §4 awq | 3 | 1 (b) | 4 |
| §5 fp8 | 2 | 1 (b) | 3 |
| §6 smoothquant | 3 | | 3 |
| §7 mx | | 1 (a) | 1 |
| §8 kv_cache | 2 | 1 (b) | 3 |
| §9 qat | 2 | | 2 |
| §10 kernel (GPU) | 3 | 1 (b) | 4 |
| §11 experiments (incl. §7's paragraph) | 4 | | 4 |
| **Total** | **28** | **11** | **39** |

Code points are earned by the `-k` groups passing with `QUANT_IMPL=skeleton` (the §10 group on
a machine with one GPU); written points by matching Appendix D within rounding (or a correct
alternative derivation). Full marks for §11 need `modules/16_quant/results.md` with your tables.

## Appendix D: answers to the written problems

<details><summary>Problem (formats) part (b): bits per weight, as stored</summary>

Eq. 5: bits per weight $= b + (\text{bits}(s) + \text{bits}(z)) / g$, with the fp32 tensor scale
of NVFP4 amortised over the whole matrix.

| layout | formula | bits / weight |
|---|---|---|
| (i) int4-g128, fp32 scale + uint8 zero | $4 + 40 / 128$ | 4.31 |
| (ii) int4-g32, same | $4 + 40 / 32$ | 5.25 |
| (iii) int8 per-channel, $K = 512$ | $8 + 40 / 512$ | 8.08 |
| (iv) MXFP4 | $4 + 8 / 32$ | 4.25 |
| (v) NVFP4, $512 \times 512$ | $4 + 8 / 16 + 32 / 262{,}144$ | 4.50 |
| (vi) nf4-g64 as stored here / bitsandbytes with double quantization | $4 + 40 / 64$  /  $4 + 8 / 64 + 32 / (64 \cdot 256)$ | 4.63 / 4.13 |
| (vii) GPTQ release, g128, fp16 scale + 4-bit zero | $4 + 20 / 128$ | 4.16 |

Row (vi), first value, is why the §11 text says NF4 "spends 4.6 bits" here: this implementation
keeps a zero-point byte that NF4 does not need; bitsandbytes drops it and quantizes the absmax
itself, which is what brings QLoRA's storage to 4.13 bits. The bytes column of §11 reports rows
(i), (ii), (iv), (v) and the first value of (vi): the actual `QTensor.nbytes()` of each layout
as this module stores it, with the block-float scales at 8 bits.

</details>

<details><summary>Problem (rtn) part (b): model size and decode bandwidth at Llama-3-8B shapes</summary>

Parameters. Per layer: $q, o$: $4096^{2} = 16{,}777{,}216$ each; $k, v$: $1024 \times 4096 =
4{,}194{,}304$ each (8 KV heads × 128); $w_1, w_3, w_2$: $14336 \times 4096 = 58{,}720{,}256$
each. Attention $41{,}943{,}040$ + FFN $176{,}160{,}768$ = $218{,}103{,}808$ per layer; ×32 =
$6{,}979{,}321{,}856$ block parameters (6.98B). Embeddings $128{,}256 \times 4096 =
525{,}336{,}576$; `lm_head` the same; total $8.03$B, which is the "8B".

| part | parameters |
|---|---|
| one block (attention + FFN) | 218.1M |
| 32 blocks | 6.979B |
| embeddings / `lm_head` | 525.3M each |
| total | 8.03B |

Bytes. Block weights $= 6.979\text{B} \times \text{bits} / 8$; `lm_head` int8 per-channel
$= 525.3 \text{ MB} + 128{,}256 \times 5 \text{ B} = 526.0$ MB; embeddings int8 per row
$= 525.8$ MB stored, one row ($4096 + 4$ B) read per token. For bf16 everything, head and
embeddings are $1.05$ GB each.

| format | bits / weight | block bytes | whole model | bytes per decode token (eq. 7) | tok/s ceiling at 4.8 TB/s | vs bf16 |
|---|---|---|---|---|---|---|
| bf16 | 16 | 13.96 GB | 16.06 GB | 15.01 GB | 320 | 1.0× |
| int8 per-channel | 8.01 | 6.99 GB | 8.04 GB | 7.51 GB | 639 | 2.0× |
| int4-g128 | 4.3125 | 3.76 GB | 4.81 GB | 4.29 GB | 1,119 | 3.5× |
| MXFP4 | 4.25 | 3.71 GB | 4.76 GB | 4.23 GB | 1,134 | 3.5× |
| NVFP4 | 4.5 | 3.93 GB | 4.98 GB | 4.45 GB | 1,078 | 3.4× |

(int8 block bytes: $6.979$ GB of codes plus $1{,}376{,}256$ rows × 5 B $= 6.9$ MB of scales and
zeros. int4-g128: $6{,}979{,}321{,}856 \times 0.5390625 = 3.762$ GB.) The int8 head is an eighth
of the 4-bit decode bytes, which is why real 4-bit releases argue about the head's format.
NVFP4 reads 5% more bytes than MXFP4 because its scale is one byte per 16 weights instead of
per 32; §7 shows that the extra quarter-bit buys the e4m3 scale that puts every block's
maximum on the grid, worth 0.015 nats of loss at RTN and 0.01 at GPTQ, far more than 5% of
bandwidth is worth.

</details>

<details><summary>Problem (gptq) part (b): the OBS update, and why the column order is free</summary>

(i) Minimise $\tfrac12 \delta^{\top} H \delta$ subject to $e_q^{\top} \delta = \operatorname{q}(w_q) - w_q$.
Lagrangian $\mathcal{L} = \tfrac12 \delta^{\top} H \delta + \lambda\,(e_q^{\top} \delta - \operatorname{q}(w_q) + w_q)$.
Stationarity: $H \delta + \lambda e_q = 0 \Rightarrow \delta = -\lambda H^{-1} e_q = -\lambda H^{-1}_{:,q}$.
Constraint: $e_q^{\top} \delta = -\lambda [H^{-1}]_{qq} = \operatorname{q}(w_q) - w_q \Rightarrow
\lambda = (w_q - \operatorname{q}(w_q)) / [H^{-1}]_{qq}$.
Hence $\delta = -\dfrac{w_q - \operatorname{q}(w_q)}{[H^{-1}]_{qq}}\, H^{-1}_{:,q}$ and
$\Delta E = \tfrac12 \delta^{\top} H \delta = \tfrac12 \lambda^{2}\, e_q^{\top} H^{-1} H H^{-1} e_q
= \tfrac12 \lambda^{2} [H^{-1}]_{qq} = \dfrac{(w_q - \operatorname{q}(w_q))^{2}}{2\,[H^{-1}]_{qq}}$, eq. 9.
After fixing $w_q$ the inverse Hessian of the remaining weights is
$H^{-1} - H^{-1}_{:,q} H^{-1}_{q,:} / [H^{-1}]_{qq}$ (one step of Gaussian elimination); applying
these steps in column order $0, 1, \dots$ produces exactly the rows of the upper Cholesky
factor $U$ of $H^{-1}$, with $H^{-1}_{q, q:} / [H^{-1}]_{qq} = U_{q, q:} / U_{qq}$, which is eq. 10.

(ii) $\Delta E$ depends on $(w_q - \operatorname{q}(w_q))^{2}$, which is different in every row, so
OBQ's greedy order is different in every row and each row needs its own sequence of $K$
inverse-Hessian updates: $O(K^{3})$ per row, $O(N K^{3})$ per matrix. GPTQ uses the same order
for all rows, so one sequence of inverses (one Cholesky, $O(K^{3})$) serves all $N$ rows and the
per-column update is a rank-one matrix operation: $O(K^{3} + N K^{2})$ per matrix, a factor
$N$ cheaper, and the paper's observation is that for large layers the order barely matters.

(iii) Act-order quantizes the columns with the largest $H_{ii}$ (the largest input energy, whose
rounding error multiplies the biggest activations) first, while the most columns are still free
to absorb their error, at the price of a `g_idx` permutation in the stored layout.

</details>

<details><summary>Problem (awq) part (b): why the salient column is decided by $x$, and what scaling costs</summary>

(i) The output error of a row from input column $j$ is $x_j (\hat w_j - w_j)$, so its expected
squared contribution is $\mathbb{E}[x_j^{2}]\; \mathbb{E}[(\hat w_j - w_j)^{2}] = \mathbb{E}[x_j^{2}]\, s^{2} / 12$
by eq. 3, with $s$ shared by the whole group. The weights' own magnitudes do not appear: the
column with the largest $\mathbb{E}[x_j^{2}]$ dominates, which is AWQ's "salient channels are
decided by the activations".

(ii) Replace $w_j \to s_j w_j$ and $x_j \to x_j / s_j$. If the group's amax is unchanged, $s$ is
unchanged, the quantization error of the stored weight is still $s^{2}/12$, and the output sees
it through $x_j / s_j$: contribution $\mathbb{E}[x_j^{2}]\, s^{2} / (12\, s_j^{2})$, a factor
$s_j^{2}$ smaller.

(iii) If $s_j |w_j|$ becomes the new amax, the group scale becomes $s' = s_j |w_j| / 7$ and every
other column's error grows from $s^{2}/12$ to $s'^{2}/12$, a factor $(s'/s)^{2} = (s_j |w_j| / \operatorname{amax})^{2}$.
The first factor rewards large $s_j$, the second punishes it as soon as the salient column
takes over the group's range; $\alpha$ in eq. 11 interpolates between $s = 1$ and
$s = \operatorname{mean}|x|$, and the grid search finds where the two effects balance on the
calibration inputs, which is why it is searched and not set to 1.

</details>

<details><summary>Problem (fp8) part (b): absolute versus relative error</summary>

(i) int8 per tensor: step $s = 50 / 127 = 0.394$; rms error $s / \sqrt{12} = 0.114$ on every
channel, including the 62 whose rms magnitude is 0.58: a 20% error.

(ii) e4m3: relative error uniform on $[-2^{-4}, 2^{-4}]$ has rms $2^{-4} / \sqrt{3} = 0.036$
(3.6%); on a value of magnitude 0.58 that is an absolute error of $0.021$. Ratio of mean squared
errors: $(0.114 / 0.021)^{2} \approx 29$, so the int8 error is about 29× fp8's, consistent with
the test's requirement that fp8's be below a tenth of int8's.

(iii) The scale is $50 / 448 = 0.112$; e4m3's smallest normal is $2^{-6}$, so values below
$2^{-6} \times 0.112 = 0.0017$ are subnormal and lose relative precision (the grid becomes
uniform with step $2^{-9} \times 0.112 = 2.2 \times 10^{-4}$). A channel 1000× smaller than
the outlier (magnitude 0.05) is still 29× above that floor and keeps its 3 bits; one 30,000×
smaller would not, which is the dynamic range ($448 / 2^{-6} \approx 2.9 \times 10^{4}$) that
makes per-tensor fp8 activations viable and per-tensor int8 ($127$) not.

</details>

<details><summary>Problem (mx) part (a): what a power-of-two scale costs</summary>

(i) $\log_2(\operatorname{amax} / s_{\text{MX}}) = \log_2 \operatorname{amax} - \lfloor \log_2 \operatorname{amax} \rfloor + 2 \in [2, 3)$,
so $\operatorname{amax} / s_{\text{MX}} \in [4, 8)$.

(ii) $\operatorname{amax} = 7 \cdot 2^{k}$: $\lfloor \log_2 7 \rfloor = 2$, so $s_{\text{MX}} = 2^{k}$ and
$\operatorname{amax} / s = 7$, above e2m1's largest magnitude 6; the maximum is stored as
$6 \cdot 2^{k}$, an error of $2^{k} = 1/7 = 14\%$ of amax (every element in $(5, 7] \cdot 2^{k}$
collapses onto 6). NVFP4: $s_{\text{NV}} = \operatorname{e4m3}(7 \cdot 2^{k} / (6 s_t))\, s_t$, so
$\operatorname{amax} / s_{\text{NV}} = 6$ up to the e4m3 rounding of the scale, a relative error
of at most $2^{-4} = 6.25\%$ and typically half that, applied to the whole block's grid rather
than clipping its top.

(iii) The maximum is clipped when $\operatorname{amax} / s \in (6, 8)$, i.e. when the fractional
part of $\log_2 \operatorname{amax}$ lies in $(\log_2 6 - 2, 1) = (0.585, 1)$: a fraction
$1 - 0.585 = 0.415$, so about 41% of blocks clip their maximum under a uniform mantissa
assumption, and the rest use between $4/6$ and all of the grid's range. That is the structural
reason MXFP4 RTN is the worst 4-bit row of §11 and why gpt-oss relies on a quantization-aware
pipeline rather than RTN.

</details>

<details><summary>Problem (kv_cache) part (b): cache bytes at Llama-3-8B shapes</summary>

Numbers per token: $2 L H_{kv} d_h = 2 \cdot 32 \cdot 8 \cdot 128 = 65{,}536$; scales per token
(one per layer, head and K/V): $2 \cdot 32 \cdot 8 = 512$, i.e. $2{,}048$ B in fp32.

| format | bytes / token | 8,192 tokens | 131,072 tokens |
|---|---|---|---|
| bf16 | $65{,}536 \times 2 = 131{,}072$ (128 KiB) | 1.07 GB | 17.2 GB |
| int8 or fp8 + fp32 scale per (token, head) | $65{,}536 + 2{,}048 = 67{,}584$ (1.03 B/elt) | 0.55 GB | 8.86 GB |
| int4 packed + fp32 scale | $32{,}768 + 2{,}048 = 34{,}816$ (0.53 B/elt) | 0.29 GB | 4.56 GB |

A single 131k-token bf16 cache (17.2 GB) is 3.6× the whole int4-g128 model of Problem (rtn)
part (b) (4.81 GB) and more than the bf16 model's weights; at long context the cache, not the
weights, is what quantization has to shrink, and int8 KV with per-(token, head) scales does it
at +0.0001 nats (§8).

</details>

<details><summary>Problem (kernel) part (b): the kernel's roofline</summary>

(i) fp16 weight: $16384^{2} \times 2 = 536{,}870{,}912$ B (537 MB). Kernel: codes
$16384^{2} / 2 = 134{,}217{,}728$ B, scales $16384 \times 128 \times 4 = 8{,}388{,}608$ B,
zeros $16384 \times 128 = 2{,}097{,}152$ B; total $144{,}703{,}488$ B (145 MB). Ratio
$536.9 / 144.7 = 3.71$.

(ii) fp16 GEMV: $536.9 \text{ MB} / 124.0\ \mu\text{s} = 4.33$ TB/s (the table's 4331 GB/s),
90% of the H200's 4.8 TB/s peak.

(iii) Break-even bandwidth: $144.7 \text{ MB} / 124.0\ \mu\text{s} = 1.17$ TB/s. At the fp16
GEMV's 4.33 TB/s the kernel would finish in $144.7 / 4.33 = 33.4\ \mu\text{s}$, $3.7\times$
faster than fp16. The measured kernel takes $195.9\ \mu\text{s}$ and moves $739$ GB/s: it is
$1.6\times$ slower than fp16 while reading $3.7\times$ fewer bytes, so it is not bandwidth-bound
but bound by its dequantization arithmetic, as the §10 Notice says.

(iv) fp16 scales ($4.19$ MB) and 4-bit zeros ($1.05$ MB): $139.5$ MB, ratio $3.85\times$. The
scale layout is worth 4% of bytes; the kernel's arithmetic is worth 160%.

</details>

## References

1. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023. https://arxiv.org/abs/2210.17323
2. E. Frantar, S. P. Singh, D. Alistarh. *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning.* NeurIPS 2022. https://arxiv.org/abs/2208.11580
3. B. Hassibi, D. G. Stork. *Second order derivatives for network pruning: Optimal Brain Surgeon.* NIPS 1992. https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html
4. J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, S. Han. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* arXiv:2306.00978, 2023 (MLSys 2024). https://arxiv.org/abs/2306.00978
5. G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han. *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.* ICML 2023. https://arxiv.org/abs/2211.10438
6. T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS 2022. https://arxiv.org/abs/2208.07339
7. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. https://arxiv.org/abs/2305.14314
8. P. Micikevicius et al. *FP8 Formats for Deep Learning.* arXiv:2209.05433, 2022. https://arxiv.org/abs/2209.05433
9. B. D. Rouhani et al. *Microscaling Data Formats for Deep Learning.* arXiv:2310.10537, 2023 (the OCP Microscaling Formats Specification v1.0: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf). https://arxiv.org/abs/2310.10537
10. OpenAI. *gpt-oss-120b & gpt-oss-20b Model Card.* arXiv:2508.10925, 2025. https://arxiv.org/abs/2508.10925
11. NVIDIA (F. Abecassis et al.). *Pretraining Large Language Models with NVFP4.* arXiv:2509.25149, 2025. https://arxiv.org/abs/2509.25149
12. Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, X. Hu. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024. https://arxiv.org/abs/2402.02750
13. Y. Bengio, N. Léonard, A. Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432, 2013. https://arxiv.org/abs/1308.3432
14. B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. https://arxiv.org/abs/1712.05877
15. Z. Liu et al. *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models.* arXiv:2305.17888, 2023. https://arxiv.org/abs/2305.17888
16. E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models.* arXiv:2408.11743, 2024. https://arxiv.org/abs/2408.11743
17. DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024. https://arxiv.org/abs/2412.19437
18. A. Grattafiori et al. (Llama Team, Meta). *The Llama 3 Herd of Models.* arXiv:2407.21783, 2024. https://arxiv.org/abs/2407.21783
19. Gemma Team, Google. *Gemma 3 Technical Report.* arXiv:2503.19786, 2025. https://arxiv.org/abs/2503.19786
20. M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, T. Blankevoort. *A White Paper on Neural Network Quantization.* arXiv:2106.08295, 2021. https://arxiv.org/abs/2106.08295
21. A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks.* ICML 2024. https://arxiv.org/abs/2402.04396
22. V. Egiazarian, A. Panferov, D. Kuznedelev, E. Frantar, A. Babenko, D. Alistarh. *Extreme Compression of Large Language Models via Additive Quantization.* ICML 2024. https://arxiv.org/abs/2401.06118
23. Z. Liu et al. *SpinQuant: LLM quantization with learned rotations.* ICLR 2025. https://arxiv.org/abs/2405.16406
