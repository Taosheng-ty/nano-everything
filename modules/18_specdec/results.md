# Module 18 results: four drafters for one frozen target

Everything here comes from `bash modules/18_specdec/experiments.sh` on one H200 (GPU-hours: 2.3
for data generation, the nine training runs and the GPU bench), `python
modules/18_specdec/make_results.py` (tables, Figure 4) and `python modules/18_specdec/make_showcase.py`.
The numbers are single-seed; see the caveats at the end.

## Recipe

- **Target**: the released base LM `data/base/ckpt/tinystories.pt` (4 layers, $d_\text{model}$ 512,
  16 heads, 22.7M parameters), frozen, run through `CachedLM` with a 2048-row RoPE table.
- **Drafter training data**: `specdec.train gen-data` samples 65,536 continuations of 32-token
  TinyStories *training* openings (each starting right after a story boundary) for 224 tokens at
  temperature 1 from the target through its cache (16.8M tokens, 3.2 min at batch 512), plus
  2,048 validation sequences from validation openings. The draft LM trains on TinyStories itself.
- **Optimiser** (all runs): AdamW β 0.9/0.95, weight decay 0.01, cosine LR 1e-3 → 1e-4, 300 warmup
  steps, batch 64 × 256 tokens, grad clip 1.0, fp32. Medusa and EAGLE: 8,000 steps; DFlash:
  16,000 steps with 16 random anchors per sequence (the 8,000-step run is reported below: the
  block drafter was still improving); draft LM: 3,000 steps.
- **Drafters**: draft LM 2 layers × $d$ 256 (6.7M); Medusa $K = 4$ `ResBlock` + own LM head
  copied from the target's, loss decay $0.8^k$ (21.5M); EAGLE one `TransformerBlock` + `fc: 2D → D`,
  loss SmoothL1(features) + 0.1 · CE (3.6M); DFlash 2 `DFlashLayer`s at $d$ 512, features from
  target layers 1, 2, 3 → `fuse: 3D → D` → RMSNorm, KV injection in every layer, trainable
  `[MASK]` row, loss weights $w_k = e^{-(k-1)/\gamma_w}$ with $\gamma_w = 7 / 4 / 2$ for blocks
  16 / 8 / 4 (7.0M).
- **Evaluation**: τ (tokens committed per verification step), acceptance rate (accepted drafts /
  proposed drafts), tokens/s and speedup against the plain cached greedy loop, on 16 held-out
  TinyStories *validation* openings × 128 greedy tokens (GPU) and 8 × 64 (CPU, 8 threads).
  Every speculative output is compared token for token with the plain loop (`lossless`).

## Training summary

| run | method | trainable params | steps | train time | final val loss (own objective) | τ (16 held-out × 128, greedy) | acceptance | lossless |
|---|---|---|---|---|---|---|---|---|
| `draft_lm` | draft LM (2L, d 256), γ = 4 | 6.7M | 3,000 | 1.9 min | 2.077 | **2.67** | 43% | yes |
| `medusa` | Medusa, K = 4 | 21.5M | 8,000 | 13.4 min | 3.535 | **1.98** | 25% | yes |
| `eagle` | EAGLE (1L), γ = 4 | 3.6M | 8,000 | 8.1 min | 2.392 | **2.86** | 48% | yes |
| `dflash_8k` | DFlash block 16, 8 anchors/seq, 8,000 steps | 7.0M | 8,000 | 8.6 min | 3.735 | 2.81 | 12% | yes |
| `dflash` | DFlash block 16 | 7.0M | 16,000 | 24.1 min | 3.575 | **3.05** | 14% | yes |
| `dflash_b8` | DFlash block 8 | 7.0M | 16,000 | 16.9 min | 2.911 | **3.07** | 30% | yes |
| `dflash_b4` | DFlash block 4 | 7.0M | 16,000 | 14.4 min | 2.150 | **2.63** | 55% | yes |
| `dflash_tokens` | DFlash block 16, token context (no target features) | 6.5M | 16,000 | 24.1 min | 3.786 | **2.77** | 12% | yes |
| `dflash_nodecay` | DFlash block 16, uniform $w_k$ | 7.0M | 16,000 | 24.1 min | 4.144 | **2.97** | 14% | yes |

Validation losses are each drafter's own training objective and are not comparable across
rows (different targets and weights); τ is. The `dflash_8k` row is the run the module first
trained; its curve had not flattened, so every DFlash run was redone at 16,000 steps with 16
anchors per sequence (the recipe in `experiments.sh`).

![training curves](results/fig_training_curves.png)

*Figure 4. Validation loss (left, each drafter's own objective, log scale) and τ on 8 held-out
prompts × 48 tokens (right) during training. EAGLE's τ is flat after 5k steps; the block
drafters keep climbing to the end of their 16k steps.*

## Bench on the GPU (16 held-out prompts × 128 tokens, greedy, batch 1, eager PyTorch, one H200)

| drafter | trainable params | τ | acceptance | tok/s | speedup | lossless |
|---|---|---|---|---|---|---|
| target alone (plain cached loop) | — | 1.00 | — | 166.9 | 1.00× | — |
| draft LM (2L d256), γ = 4 | 6.7M | 2.67 | 43% | 123.5 | **0.74×** | yes |
| draft LM (2L d256), γ = 8 | 6.7M | 3.09 | 27% | 87.8 | **0.53×** | yes |
| Medusa, K = 4 | 21.5M | 1.98 | 25% | 259.2 | **1.55×** | yes |
| EAGLE (1L), γ = 4 | 3.6M | 2.86 | 48% | 178.1 | **1.07×** | yes |
| EAGLE (1L), γ = 8 | 3.6M | 3.33 | 30% | 137.8 | **0.83×** | yes |
| DFlash (2L), block 16 | 7.0M | **3.05** | 14% | 258.3 | **1.55×** | yes |
| DFlash block 16 run at block 8 | 7.0M | 2.61 | 24% | 230.4 | 1.38× | yes |
| DFlash trained at block 8 | 7.0M | **3.07** | 30% | 274.0 | **1.64×** | yes |
| DFlash trained at block 4 | 7.0M | 2.63 | 55% | 235.0 | 1.41× | yes |
| DFlash block 16, token context (no target features) | 6.5M | 2.77 | 12% | 237.4 | 1.42× | yes |
| DFlash block 16, no loss decay (uniform $w_k$) | 7.0M | 2.97 | 14% | 254.1 | 1.52× | yes |

## Bench on the CPU (8 held-out prompts × 64 tokens, greedy, batch 1, eager PyTorch, 8 threads)

| drafter | trainable params | τ | acceptance | tok/s | speedup | lossless |
|---|---|---|---|---|---|---|
| target alone (plain cached loop) | — | 1.00 | — | 87.2 | 1.00× | — |
| draft LM (2L d256), γ = 4 | 6.7M | 2.62 | 41% | 132.4 | 1.52× | yes |
| draft LM (2L d256), γ = 8 | 6.7M | 2.91 | 25% | 93.3 | 1.07× | yes |
| Medusa, K = 4 | 21.5M | 1.93 | 24% | 135.7 | 1.56× | yes |
| EAGLE (1L), γ = 4 | 3.6M | 2.70 | 44% | 110.9 | 1.27× | yes |
| EAGLE (1L), γ = 8 | 3.6M | 3.13 | 27% | 72.4 | 0.83× | yes |
| DFlash (2L), block 16 | 7.0M | **3.09** | 14% | 155.6 | **1.78×** | yes |
| DFlash block 16 run at block 8 | 7.0M | 2.68 | 25% | 158.7 | 1.82× | yes |
| DFlash trained at block 8 | 7.0M | 2.92 | 28% | 145.5 | 1.67× | yes |
| DFlash trained at block 4 | 7.0M | 2.58 | 53% | 170.0 | **1.95×** | yes |
| DFlash block 16, token context (no target features) | 6.5M | 2.57 | 11% | 114.6 | 1.31× | yes |
| DFlash block 16, no loss decay (uniform $w_k$) | 7.0M | 2.75 | 12% | 115.8 | 1.33× | yes |

CPU timings are noisier than GPU ones (a shared 96-core host; the token-context and no-decay
rows run the same architecture as the block-16 row and should cost the same per step, yet
time 25% slower): read the CPU tok/s column to ±15%.

## Reading

- **(a) Draft LM against Medusa.** In τ the independent 6.7M draft LM wins (2.67 vs 1.98 at
  γ = 4; 43% vs 25% of drafts accepted): a real language model that attends to the whole prefix
  guesses better than four heads that each read one vector and cannot see each other's guesses.
  In wall-clock the order flips, and on the GPU the draft LM is *slower than no speculation at
  all* (0.74×; 1.52× on CPU): it pays four sequential forwards per step, and on a 4-layer
  target at batch 1 each of those is launch-bound and costs almost as much as a target step,
  while Medusa's drafting is four matmuls. Going to γ = 8 raises the draft LM's τ to 3.09 but
  halves its acceptance rate and lowers its speed further (0.53×): eq. 3's saturation in
  practice; drafts beyond the fourth are rarely reached and always paid for.
- **(b) EAGLE against Medusa.** τ 2.86 vs 1.98 with six times fewer trainable parameters (3.6M vs
  21.5M) and twice the acceptance rate (48% vs 25%): the feedback of the drafter's own
  $\hat f$ makes the drafts a coherent continuation (the `play --trace` output shows whole
  clauses accepted), where Medusa's heads emit marginals. EAGLE also beats the draft LM at
  half its size, because it starts from the target's feature rather than from tokens. The
  wall-clock gain is small (1.07× GPU, 1.27× CPU) for the same reason as in (a): γ sequential
  one-layer forwards plus γ LM-head matmuls. EAGLE's real implementations hide this behind CUDA
  graphs and amortise it with draft trees; at γ = 8 the chain here reaches τ 3.33 and 0.83×.
- **(c) DFlash against EAGLE.** τ 3.05 vs 2.86 (2.05 vs 1.86 accepted drafts per step) and a
  wall-clock speedup of 1.55× vs 1.07× on the GPU and 1.78× vs 1.27× on the CPU: the one
  block forward per iteration is the point, and it is why DFlash ties Medusa's speed while
  committing 50% more tokens per step. The 14% acceptance *rate* is not low drafting quality
  but the block's length: acceptance is a prefix, so positions 6–15 are almost never reached
  (and, in the gallery, the drafter fills them with runs of commas and periods, its
  unconditional guess when the earlier masks are themselves uncertain; a rejected draft costs
  nothing). The block drafter needed twice EAGLE's steps: at 8,000 steps it was at τ 2.81 and
  still climbing (`dflash_8k`), where EAGLE's curve was flat after 5,000.
- **(d) Ablations and block-size generalisation.** *Block 8 trained* ties block 16 (3.07 vs
  3.05) with half the draft tokens per forward and is the fastest feature drafter on the GPU
  (1.64×); *block 4* reaches 2.63 against its ceiling of 4 (55% acceptance), the clearest sign
  that eq. 3's saturation has set in by γ ≈ 7 for this target. The *block-16 drafter run at
  block 8* keeps 2.61 of its 3.05 (lossless, no retraining), against 3.07 for the drafter
  trained at 8: it generalises down with a loss, exactly the paper's Table 8 pattern (6.33 →
  5.09 on MATH-500, and larger-trained drafters generalise to smaller test blocks but not the
  reverse). *Token context instead of target features* costs 0.28 τ (2.77 vs 3.05) at the same
  architecture and cost: the injected hidden states carry what the drafter cannot recover from
  the tokens, the target's own state. *Uniform loss weights* cost 0.08 τ (2.97 vs 3.05), within
  what we would call noise for one seed; the paper reports the decay mainly as faster
  convergence, which matches the curves here.

**Caveats.** Single seed throughout; the same DFlash drafter measures τ 3.05 on the 16-prompt
GPU set, 3.09 on the 8-prompt CPU set and 2.71 on the eight hand-written prompts of the test
file, so differences below about 0.15 between rows are not resolved. All timings are eager
PyTorch at batch 1 on a 4-layer target, where every forward is launch-bound: a plain step
costs 6 ms on the H200 whether it processes 1 or 16 tokens, which flatters methods with few
forwards (Medusa, DFlash) and punishes methods with many (draft LM, EAGLE); CUDA graphs would
change the absolute numbers but not the ordering of $T_\text{draft}$. TinyStories greedy
continuations are unusually predictable, so every τ here is higher than the same drafter would
reach on chat or code; the paper's τ 6.49 on Qwen3-8B uses a 5-layer drafter, 800K training
samples and reasoning tasks, none of which this module reproduces.

## Showcase

`modules/18_specdec/results/showcase.md` lists the 16 fixed prompts with τ, acceptance rate,
steps and the lossless check (16/16 identical to the plain loop; mean τ 2.98, median 2.98, min
2.46, max 3.56). The gallery shows the upper-median prompt (τ 3.05) and the best prompt (τ 3.56).
