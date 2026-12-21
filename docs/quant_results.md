# Quantization tutorial: experimental results

## tinystories: weight-only PTQ, W8A8, QAT

Fixed validation protocol: 100 seeded batches of 32 × 256 tokens, identical for every row; calibration: 128 random 256-token windows of the training ids (GPTQ / AWQ / SmoothQuant). Decode tok/s: one request, greedy, 128 new tokens through Module 1's engine (Triton attention, no speculation) on one NVIDIA H200, eager and with the engine's CUDA graphs (Module 1, §10). A 4-layer model is launch-bound in eager mode (every format pays about the same per-step Python cost, and the Triton launcher more than cuBLAS), so the eager column is noise on a shared host; the CUDA-graph column is device time and is the one to read. Even there the model is far too small to be bandwidth-bound (see the kernel benchmark below). 'identical' is the share of 32 prompts whose 32 greedy tokens equal the fp16 model's; 'prefix' is the mean fraction of those tokens before the first divergence. The fp32 model scores 1.2747.

| format | method | val loss | Δ vs fp16 | ppl | model MB | block-weight MB | bytes / token | tok/s eager | tok/s CUDA graphs | identical | prefix |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | - | 1.2747 | +0.0000 | 3.58 | 45.4 | 24.9 | 35.1 MB | 165 | 1297 | 1.00 | 1.00 |
| int8 | rtn | 1.2749 | +0.0002 | 3.58 | 22.9 | 12.6 | 17.7 MB | 149 | 794 | 0.78 | 0.85 |
| int8 | gptq | 1.2748 | +0.0001 | 3.58 | 22.9 | 12.6 | 17.7 MB | 142 | 739 | 0.88 | 0.91 |
| int8 | awq | 1.2749 | +0.0002 | 3.58 | 22.9 | 12.6 | 17.7 MB | 146 | 802 | 0.84 | 0.92 |
| int4-g128 | rtn | 1.3044 | +0.0297 | 3.69 | 17.1 | 6.7 | 11.9 MB | 105 | 848 | 0.03 | 0.30 |
| int4-g128 | gptq | 1.2921 | +0.0174 | 3.64 | 17.1 | 6.7 | 11.9 MB | 143 | 823 | 0.12 | 0.39 |
| int4-g128 | awq | 1.3019 | +0.0272 | 3.68 | 17.1 | 6.7 | 11.9 MB | 146 | 939 | 0.09 | 0.33 |
| int4-g32 | rtn | 1.2932 | +0.0185 | 3.64 | 18.5 | 8.2 | 13.3 MB | 149 | 950 | 0.12 | 0.39 |
| int4-g32 | gptq | 1.2858 | +0.0111 | 3.62 | 18.5 | 8.2 | 13.3 MB | 117 | 883 | 0.22 | 0.37 |
| int4-g32 | awq | 1.2912 | +0.0165 | 3.64 | 18.5 | 8.2 | 13.3 MB | 143 | 882 | 0.22 | 0.42 |
| mxfp4 | rtn | 1.3138 | +0.0391 | 3.72 | 17.0 | 6.6 | 11.8 MB | 81 | 510 | 0.03 | 0.26 |
| mxfp4 | gptq | 1.2997 | +0.0250 | 3.67 | 17.0 | 6.6 | 11.8 MB | 86 | 502 | 0.12 | 0.41 |
| nvfp4 | rtn | 1.2982 | +0.0235 | 3.66 | 17.3 | 7.0 | 12.2 MB | 85 | 495 | 0.03 | 0.30 |
| nvfp4 | gptq | 1.2902 | +0.0155 | 3.63 | 17.3 | 7.0 | 12.2 MB | 85 | 504 | 0.28 | 0.50 |
| nf4-g64 | rtn | 1.2974 | +0.0227 | 3.66 | 17.5 | 7.2 | 12.4 MB | 109 | 680 | 0.03 | 0.28 |
| fp8 | rtn | 1.2764 | +0.0017 | 3.58 | 22.9 | 12.6 | 17.7 MB | 159 | 878 | 0.56 | 0.69 |
| fp8-w8a8 | fp8 | 1.2792 | +0.0045 | 3.59 | 22.9 | 12.5 | 17.7 MB | 106 | 852 | 0.34 | 0.58 |
| fp8-w8a8-pertensor | fp8 | 1.2801 | +0.0054 | 3.60 | 22.7 | 12.5 | 17.6 MB | 113 | 894 | 0.47 | 0.61 |
| w8a8 | smooth | 1.2762 | +0.0015 | 3.58 | 22.9 | 12.5 | 17.7 MB | 95 | 532 | 0.53 | 0.75 |
| w8a8-pertensor | smooth | 1.3041 | +0.0294 | 3.68 | 22.9 | 12.5 | 17.7 MB | 91 | 526 | 0.47 | 0.66 |
| w8a8-pertensor-nosmooth | smooth | 1.6153 | +0.3406 | 5.03 | 22.9 | 12.5 | 17.7 MB | 84 | 526 | 0.03 | 0.30 |
| int4-g128 | qat | 1.2886 | +0.0139 | 3.63 | 17.1 | 6.7 | 11.9 MB | 140 | 931 | 0.12 | 0.37 |
| int4-g128 | qlora | 1.2863 | +0.0116 | 3.62 | 19.5 | 0.0 | 11.9 MB | 97 | 683 | 0.09 | 0.32 |

Worst greedy divergence per selected row (prompt → fp16 continuation | quantized continuation; number = tokens before the first difference):

- int4-g128 rtn (0 tokens agree): “It was snowing outside. Max put on his warm coat and” → hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ba | went out to play. He saw a big hill and decided to climb it.
As Max climbed the hill, he met a little bird. Th
- int4-g128 gptq (0 tokens agree): “It was snowing outside. Max put on his warm coat and” → hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ba | went out to play. He saw a big hill and decided to climb it. When he got to the top, he saw a big, scary bird.
- mxfp4 rtn (0 tokens agree): “Sam was scared of the dark. Every night, his dad would” → tell him to stay inside and be safe. But Sam was too scared to go out.
One day, Sam's dad said, "Sam, I have | say, "It's okay, Sam. I will keep you safe."
One day, Sam saw a big, scary shadow in the sky. He was
- mxfp4 gptq (0 tokens agree): “It was snowing outside. Max put on his warm coat and” → hat and ran outside. He was so excited to play in the snow.
Max started to build a snowman. He rolled a big ba | went outside. He saw a big hill and decided to slide down it. He was so excited!
Max ran up the hill and slid 
- w8a8-pertensor-nosmooth smooth (0 tokens agree): “The sun went down and the stars came out. Emma” → was so happy. She knew that the sun would always be there to help her. And from that day on, Emma and the sun  | and her mom went home. They were happy and tired. They had a fun day at the park.
<|endoftext|>

## owt: weight-only PTQ, W8A8, QAT

Fixed validation protocol: 100 seeded batches of 32 × 256 tokens, identical for every row; calibration: 128 random 256-token windows of the training ids (GPTQ / AWQ / SmoothQuant). Decode tok/s: one request, greedy, 128 new tokens through Module 1's engine (Triton attention, no speculation) on one NVIDIA H200, eager and with the engine's CUDA graphs (Module 1, §10). A 4-layer model is launch-bound in eager mode (every format pays about the same per-step Python cost, and the Triton launcher more than cuBLAS), so the eager column is noise on a shared host; the CUDA-graph column is device time and is the one to read. Even there the model is far too small to be bandwidth-bound (see the kernel benchmark below). 'identical' is the share of 32 prompts whose 32 greedy tokens equal the fp16 model's; 'prefix' is the mean fraction of those tokens before the first divergence. The fp32 model scores 3.9703.

| format | method | val loss | Δ vs fp16 | ppl | model MB | block-weight MB | bytes / token | tok/s eager | tok/s CUDA graphs | identical | prefix |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | - | 3.9703 | +0.0000 | 53.00 | 90.4 | 24.9 | 57.7 MB | 176 | 1177 | 1.00 | 1.00 |
| int8 | rtn | 3.9705 | +0.0002 | 53.01 | 45.6 | 12.6 | 29.1 MB | 148 | 703 | 0.59 | 0.71 |
| int8 | gptq | 3.9704 | +0.0002 | 53.01 | 45.6 | 12.6 | 29.1 MB | 144 | 715 | 0.72 | 0.80 |
| int8 | awq | 3.9705 | +0.0002 | 53.01 | 45.6 | 12.6 | 29.1 MB | 144 | 715 | 0.66 | 0.76 |
| int4-g128 | rtn | 3.9976 | +0.0273 | 54.47 | 39.8 | 6.7 | 23.3 MB | 139 | 801 | 0.03 | 0.19 |
| int4-g128 | gptq | 3.9893 | +0.0191 | 54.02 | 39.8 | 6.7 | 23.3 MB | 131 | 826 | 0.12 | 0.37 |
| int4-g128 | awq | 3.9965 | +0.0262 | 54.41 | 39.8 | 6.7 | 23.3 MB | 144 | 817 | 0.03 | 0.20 |
| int4-g32 | rtn | 3.9871 | +0.0168 | 53.90 | 41.2 | 8.2 | 24.7 MB | 143 | 832 | 0.09 | 0.26 |
| int4-g32 | gptq | 3.9822 | +0.0119 | 53.63 | 41.2 | 8.2 | 24.7 MB | 143 | 838 | 0.16 | 0.34 |
| int4-g32 | awq | 3.9867 | +0.0164 | 53.87 | 41.2 | 8.2 | 24.7 MB | 137 | 829 | 0.22 | 0.34 |
| mxfp4 | rtn | 4.0071 | +0.0368 | 54.99 | 39.7 | 6.6 | 23.2 MB | 83 | 441 | 0.09 | 0.22 |
| mxfp4 | gptq | 3.9984 | +0.0281 | 54.51 | 39.7 | 6.6 | 23.2 MB | 85 | 468 | 0.09 | 0.19 |
| nvfp4 | rtn | 3.9924 | +0.0221 | 54.19 | 40.1 | 7.0 | 23.5 MB | 86 | 479 | 0.03 | 0.20 |
| nvfp4 | gptq | 3.9874 | +0.0171 | 53.91 | 40.1 | 7.0 | 23.5 MB | 84 | 476 | 0.28 | 0.49 |
| nf4-g64 | rtn | 3.9918 | +0.0215 | 54.15 | 40.3 | 7.2 | 23.7 MB | 103 | 616 | 0.12 | 0.26 |
| fp8 | rtn | 3.9720 | +0.0017 | 53.09 | 45.6 | 12.6 | 29.1 MB | 160 | 784 | 0.47 | 0.66 |
| fp8-w8a8 | fp8 | 3.9754 | +0.0051 | 53.27 | 45.6 | 12.5 | 29.0 MB | 110 | 819 | 0.22 | 0.43 |
| fp8-w8a8-pertensor | fp8 | 3.9758 | +0.0055 | 53.29 | 45.4 | 12.5 | 28.8 MB | 104 | 895 | 0.25 | 0.38 |
| w8a8 | smooth | 3.9720 | +0.0017 | 53.09 | 45.6 | 12.5 | 29.0 MB | 94 | 506 | 0.56 | 0.67 |
| w8a8-pertensor | smooth | 4.0077 | +0.0374 | 55.02 | 45.6 | 12.5 | 29.0 MB | 92 | 485 | 0.09 | 0.27 |
| w8a8-pertensor-nosmooth | smooth | 4.3005 | +0.3303 | 73.74 | 45.6 | 12.5 | 29.0 MB | 86 | 509 | 0.00 | 0.09 |

Worst greedy divergence per selected row (prompt → fp16 continuation | quantized continuation; number = tokens before the first difference):

- int4-g128 rtn (0 tokens agree): “The film, directed by” → Michael G. Kennedy, is based on a screenplay by the American filmmaker, who is also a filmmaker.

The film is  | the director of the film, is a film directed by the director of the film, The New York Times, and directed by 
- int4-g128 gptq (0 tokens agree): “The film, directed by” → Michael G. Kennedy, is based on a screenplay by the American filmmaker, who is also a filmmaker.

The film is  | the director of the film, is based on the film’s soundtrack, which is based on the film’s soundtrack.

The fil
- mxfp4 rtn (0 tokens agree): “The team won the championship after” → winning the championship in the first round of the playoffs.

The team won the first round of the playoffs in  | the first round of the playoffs.

The team's first win was the first time the team won the championship since 
- mxfp4 gptq (0 tokens agree): “The team won the championship after” → winning the championship in the first round of the playoffs.

The team won the first round of the playoffs in  | the first round of the playoffs.

The team's first win was the first time the team won the first round of the 
- w8a8-pertensor-nosmooth smooth (0 tokens agree): “Doctors recommend that patients” → with a high risk of developing a disease or a high risk of developing a disease or a high risk of developing a | have a right to access the right to access the right to access the right to access the right to access the rig

![](quant_results/loss_vs_format.png)

## tinystories: KV-cache quantization

| K/V format | val loss | Δ | KV bytes / element |
|---|---|---|---|
| none | 1.2747 | +0.0000 | 2 |
| int8 | 1.2748 | +0.0001 | 1 |
| fp8 | 1.2759 | +0.0012 | 1 |
| fp8-e5m2 | 1.2798 | +0.0051 | 1 |
| int4 | 1.2998 | +0.0251 | 0.5 |
| k-int4 | 1.2961 | +0.0214 | 1.25 |
| v-int4 | 1.2783 | +0.0036 | 1.25 |

![](quant_results/kv_loss_by_position_tinystories.png)

## owt: KV-cache quantization

| K/V format | val loss | Δ | KV bytes / element |
|---|---|---|---|
| none | 3.9703 | +0.0000 | 2 |
| int8 | 3.9703 | +0.0001 | 1 |
| fp8 | 3.9714 | +0.0011 | 1 |
| fp8-e5m2 | 3.9746 | +0.0043 | 1 |
| int4 | 3.9927 | +0.0224 | 0.5 |
| k-int4 | 3.9898 | +0.0195 | 1.25 |
| v-int4 | 3.9733 | +0.0030 | 1.25 |

![](quant_results/kv_loss_by_position_owt.png)

## tinystories: QAT (int4-g128, STE) from the GPTQ model

400 steps, batch 64 × 256, AdamW, cosine 0.0001 → 1e-05. fp32 base 1.2747; RTN 1.3043; GPTQ 1.2921.

| run | val loss at step 0 | final val loss | Δ vs fp32 base | minutes |
|---|---|---|---|---|
| QAT int4-g128 (fake-quant forward, STE backward), exported to packed int4 | 1.2928 | 1.2886 | +0.0139 | 0.8 |
| fp32 control: same steps, no quantization | 1.2747 | 1.2743 | -0.0004 | 0.7 |
| fp32 control, then RTN int4-g128 | – | 1.3038 | +0.0291 | – |
| QLoRA: frozen GPTQ int4 base + fp32 adapters (618,496 params) | 1.2921 | 1.2862 | +0.0116 | 0.7 |

![](quant_results/qat_tinystories.png)

## W4A16 kernel microbenchmark (NVIDIA H200)

Square weight matrices, fp16 activations, batch of M rows (M = 1 is decode). Device time per call, measured by replaying a CUDA graph of 20 calls (the eager columns include the host-side launch cost: PyTorch's cuBLAS call vs the Triton launcher plus the split-K reduction). The kernel reads 4-bit codes plus one fp32 scale and one uint8 zero per 128 weights; 'kernel GB/s' counts those bytes.

| n | M | fp16 GEMV µs | int4 dequant + GEMV µs | W4A16 Triton µs | fp16 GB/s | kernel GB/s (int4 bytes) | W4A16 / fp16 speed | eager fp16 µs | eager W4A16 µs | max abs err |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 3.1 | 21.7 | 8.5 | 172 | 17 | 0.36x | 21.2 | 95.4 | 0.000 |
| 512 | 8 | 3.2 | 21.7 | 6.6 | 165 | 22 | 0.49x | 20.1 | 90.2 | 0.001 |
| 1024 | 1 | 7.4 | 34.8 | 8.9 | 283 | 64 | 0.83x | 19.9 | 101.5 | 0.000 |
| 1024 | 8 | 3.9 | 31.1 | 7.8 | 541 | 72 | 0.50x | 19.9 | 90.7 | 0.001 |
| 2048 | 1 | 5.2 | 81.1 | 10.7 | 1628 | 211 | 0.48x | 22.1 | 95.0 | 0.001 |
| 2048 | 8 | 5.3 | 81.2 | 13.7 | 1579 | 165 | 0.39x | 20.5 | 90.5 | 0.001 |
| 4096 | 1 | 10.1 | 307.4 | 19.7 | 3311 | 458 | 0.51x | 24.6 | 92.2 | 0.002 |
| 4096 | 8 | 9.5 | 307.5 | 28.4 | 3531 | 319 | 0.33x | 24.5 | 92.4 | 0.002 |
| 8192 | 1 | 38.2 | 1174.9 | 55.8 | 3510 | 649 | 0.69x | 39.4 | 95.0 | 0.002 |
| 8192 | 8 | 39.1 | 1175.7 | 93.4 | 3432 | 387 | 0.42x | 40.2 | 97.7 | 0.004 |
| 16384 | 1 | 124.0 | 4591.1 | 195.9 | 4331 | 739 | 0.63x | 125.3 | 201.1 | 0.004 |
| 16384 | 8 | 120.7 | 4590.1 | 358.1 | 4448 | 404 | 0.34x | 123.5 | 363.7 | 0.005 |

![](quant_results/gemv_bandwidth.png)

## tinystories: activation outliers before and after SmoothQuant

![](quant_results/activation_outliers_tinystories.png)

## owt: activation outliers before and after SmoothQuant

![](quant_results/activation_outliers_owt.png)
