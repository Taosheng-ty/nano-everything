## Training summary

| run | method | trainable params | steps | train time | final val loss | τ (16 held-out × 128, greedy) | acceptance | lossless |
|---|---|---|---|---|---|---|---|---|
| `draft_lm` | draft LM (2L, d 256), γ = 4 | 6.7M | 3000 | 1.9 min | 2.077 | **2.67** | 43% | yes |
| `medusa` | Medusa, K = 4 | 21.5M | 8000 | 13.4 min | 3.535 | **1.98** | 25% | yes |
| `eagle` | EAGLE (1L), γ = 4 | 3.6M | 8000 | 8.1 min | 2.392 | **2.86** | 48% | yes |
| `dflash` | DFlash block 16 | 7.0M | 16000 | 24.1 min | 3.575 | **3.05** | 14% | yes |
| `dflash_b8` | DFlash block 8 | 7.0M | 16000 | 16.9 min | 2.911 | **3.07** | 30% | yes |
| `dflash_b4` | DFlash block 4 | 7.0M | 16000 | 14.4 min | 2.150 | **2.63** | 55% | yes |
| `dflash_tokens` | DFlash block 16, token context | 6.5M | 16000 | 24.1 min | 3.786 | **2.77** | 12% | yes |
| `dflash_nodecay` | DFlash block 16, uniform w_k | 7.0M | 16000 | 24.1 min | 4.144 | **2.97** | 14% | yes |

## Bench on cuda (16 held-out prompts × 128 tokens, greedy, batch 1, eager PyTorch)

| drafter | trainable params | τ | acceptance | tok/s (cuda) | speedup | lossless |
|---|---|---|---|---|---|---|
| target alone (plain cached loop) | — | 1.00 | — | 166.9 | 1.00× | — |
| draft LM (2L d256), γ=4 | 6.7M | **2.67** | 43% | 123.5 | **0.74×** | yes |
| draft LM (2L d256), γ=8 | 6.7M | **3.09** | 27% | 87.8 | **0.53×** | yes |
| Medusa, K=4 | 21.5M | **1.98** | 25% | 259.2 | **1.55×** | yes |
| EAGLE (1L), γ=4 | 3.6M | **2.86** | 48% | 178.1 | **1.07×** | yes |
| EAGLE (1L), γ=8 | 3.6M | **3.33** | 30% | 137.8 | **0.83×** | yes |
| DFlash (2L), block 16 | 7.0M | **3.05** | 14% | 258.3 | **1.55×** | yes |
| DFlash block 16 run at block 8 | 7.0M | **2.61** | 24% | 230.4 | **1.38×** | yes |
| DFlash trained at block 8 | 7.0M | **3.07** | 30% | 274.0 | **1.64×** | yes |
| DFlash trained at block 4 | 7.0M | **2.63** | 55% | 235.0 | **1.41×** | yes |
| DFlash block 16, token context (no target features) | 6.5M | **2.77** | 12% | 237.4 | **1.42×** | yes |
| DFlash block 16, no loss decay (uniform w_k) | 7.0M | **2.97** | 14% | 254.1 | **1.52×** | yes |

## Bench on cpu (8 held-out prompts × 64 tokens, greedy, batch 1, eager PyTorch)

| drafter | trainable params | τ | acceptance | tok/s (cpu) | speedup | lossless |
|---|---|---|---|---|---|---|
| target alone (plain cached loop) | — | 1.00 | — | 87.2 | 1.00× | — |
| draft LM (2L d256), γ=4 | 6.7M | **2.62** | 41% | 132.4 | **1.52×** | yes |
| draft LM (2L d256), γ=8 | 6.7M | **2.91** | 25% | 93.3 | **1.07×** | yes |
| Medusa, K=4 | 21.5M | **1.93** | 24% | 135.7 | **1.56×** | yes |
| EAGLE (1L), γ=4 | 3.6M | **2.70** | 44% | 110.9 | **1.27×** | yes |
| EAGLE (1L), γ=8 | 3.6M | **3.13** | 27% | 72.4 | **0.83×** | yes |
| DFlash (2L), block 16 | 7.0M | **3.09** | 14% | 155.6 | **1.78×** | yes |
| DFlash block 16 run at block 8 | 7.0M | **2.68** | 25% | 158.7 | **1.82×** | yes |
| DFlash trained at block 8 | 7.0M | **2.92** | 28% | 145.5 | **1.67×** | yes |
| DFlash trained at block 4 | 7.0M | **2.58** | 53% | 170.0 | **1.95×** | yes |
| DFlash block 16, token context (no target features) | 6.5M | **2.57** | 11% | 114.6 | **1.31×** | yes |
| DFlash block 16, no loss decay (uniform w_k) | 7.0M | **2.75** | 12% | 115.8 | **1.33×** | yes |
