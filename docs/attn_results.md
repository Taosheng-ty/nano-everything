# Attention variants: experimental results

All matched runs: TinyStories, 10k BPE, context 256, batch 64, 10k steps (164M tokens), cosine LR 1e-3 → 1e-4 (500 warmup), AdamW (β 0.9/0.95, wd 0.01), fp32, seed 42, one H200 (shared host, so tok/s are indicative). Only `layer.attn` differs; embeddings, FFNs and depth are the base model's. Validation loss uses a fixed seeded set of windows holding 1.6M tokens, identical for every run and every context length. Decode speed is the eager-PyTorch cached loop in `attn_reference.generate` (prefill 128 random tokens, 128 decode steps), measured on a GPU that was shared with a serving job at the time, so the ms/step numbers carry about ±2 ms of noise; the batch-1 numbers are all launch-bound (about 9 ms for 4 layers of small kernels) and should be read as equal.

## Matched-budget table

| variant | params (total / mixer) | val loss @256 | @512 | @1024 | cache B/token @256 | cache @32k (MiB) | decode ms/step b=1 | b=64 | train tok/s |
|---|---|---|---|---|---|---|---|---|---|
| MHA (16 KV heads) | 22.7M / 4.19M | **1.4617** | 2.038 | 3.129 | 16,384 | 512.0 | 6.41 | 7.10 | 201k |
| GQA (4 KV heads) | 21.1M / 2.62M | **1.4767** | 1.778 | 2.884 | 4,096 | 128.0 | 6.60 | 7.60 | 196k |
| MLA (d_c 128 + RoPE 16) | 21.9M / 3.44M | **1.4775** | 2.721 | 4.094 | 2,304 | 72.0 | 8.55 | 8.07 | 203k |
| Sliding window W=64 | 22.7M / 4.19M | **1.4776** | 1.435 | 1.415 | 4,096 | 1.0 | 7.23 | 7.11 | 196k |
| Gated DeltaNet | 22.8M / 4.25M | **1.4384** | 1.388 | 1.363 | 2,240 | 0.5 | 6.10 | 6.49 | 179k |
| Hybrid 3 GDN : 1 GQA | 22.3M / 3.84M | **1.4383** | 1.416 | 1.503 | 2,704 | 32.4 | 6.37 | 6.53 | 183k |

![](attn_results/val_loss_vs_steps.png)

![](attn_results/cache_vs_context.png)

![](attn_results/length_extrapolation.png)

![](attn_results/decode_speed.png)

## MHA → GQA conversion (Ainslie et al. 2023)

The base 20k-step MHA checkpoint, converted to 4 KV heads by mean-pooling each group's K and V projections, then uptrained for 1k steps at LR 3e-4 → 3e-5; the control continues the MHA model for the same 1k steps.

| run | val loss right after conversion | after 1k steps | cache B/token |
|---|---|---|---|
| mha_cont (control) | 1.2749 | 1.2856 | 16,384 |
| gqa_uptrain (mean-pooled, 4 KV heads) | 5.1236 | 1.4907 | 4,096 |

![](attn_results/conversion.png)

