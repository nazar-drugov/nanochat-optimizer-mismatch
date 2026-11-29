# E=16 fine-tuning pilot complete

**2026-11-29, 09:26 Eastern.** Nazar’s coordinator 30865260 completed
successfully at 09:22:12. All 414 branches completed, including 360 initial
trials, 36 at the first 2× LR extension and 18 at the second 4× extension.
All 24 selected LR cells are bracketed, with zero divergent runs. Every
W&B ID was verified against its authoritative source digest, checkpoint
steps and final scalar summary. Nazar’s jobs prepared offline histories. Harry
uploaded from the public authoritative results using the same deterministic IDs.
The first batch timed out during immediate cloud verification; a delayed
independent API check confirmed all histories. All three new sparsity pilots
are complete.

## Selected endpoints

Loss, learning and forgetting are in nats/token. Learning and forgetting
are mean ± sample SD over three FT seeds using the same seed-42 base.
Matrix LRs are in units of 10^-3. Loss columns are means.

### StarCoderData

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 1.0913 | 3.2027 | 1.5758 | 1.3048 ± 0.0043 | 0.2824 ± 0.0094 |
| 60 | adamw → muon | 1.8079 | 3.3230 | 1.5692 | 1.3114 ± 0.0012 | 0.4027 ± 0.0128 |
| 60 | muon → adamw | 0.5457 | 3.3883 | 1.6572 | 1.1660 ± 0.0137 | 0.5021 ± 0.0363 |
| 60 | muon → muon | 1.8079 | 3.5275 | 1.5377 | 1.2855 ± 0.0026 | 0.6413 ± 0.0303 |
| 240 | adamw → adamw | 1.0913 | 3.5624 | 1.3286 | 1.5519 ± 0.0025 | 0.6421 ± 0.0141 |
| 240 | adamw → muon | 1.8079 | 3.8930 | 1.3087 | 1.5719 ± 0.0019 | 0.9727 ± 0.0168 |
| 240 | muon → adamw | 0.5457 | 3.5893 | 1.3550 | 1.4682 ± 0.0024 | 0.7031 ± 0.0232 |
| 240 | muon → muon | 0.9039 | 3.5639 | 1.2864 | 1.5368 ± 0.0013 | 0.6777 ± 0.0125 |
| 960 | adamw → adamw | 1.0913 | 4.0493 | 1.1545 | 1.7261 ± 0.0008 | 1.1291 ± 0.0143 |
| 960 | adamw → muon | 0.9039 | 3.7896 | 1.1237 | 1.7569 ± 0.0011 | 0.8694 ± 0.0127 |
| 960 | muon → adamw | 0.5457 | 3.9042 | 1.1609 | 1.6623 ± 0.0003 | 1.0180 ± 0.0138 |
| 960 | muon → muon | 0.9039 | 4.0343 | 1.1051 | 1.7181 ± 0.0005 | 1.1481 ± 0.0086 |

### WikiText-103

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 0.2728 | 2.9991 | 3.0265 | 0.1620 ± 0.0022 | 0.0788 ± 0.0013 |
| 60 | adamw → muon | 0.9039 | 3.0615 | 3.0263 | 0.1622 ± 0.0031 | 0.1412 ± 0.0041 |
| 60 | muon → adamw | 0.1364 | 2.9739 | 3.0095 | 0.1339 ± 0.0021 | 0.0877 ± 0.0012 |
| 60 | muon → muon | 0.4520 | 2.9946 | 2.9885 | 0.1549 ± 0.0023 | 0.1084 ± 0.0010 |
| 240 | adamw → adamw | 0.5457 | 3.1478 | 2.9169 | 0.2716 ± 0.0007 | 0.2276 ± 0.0051 |
| 240 | adamw → muon | 0.9039 | 3.2084 | 2.9094 | 0.2791 ± 0.0011 | 0.2881 ± 0.0039 |
| 240 | muon → adamw | 0.2728 | 3.0819 | 2.9124 | 0.2310 ± 0.0007 | 0.1957 ± 0.0006 |
| 240 | muon → muon | 0.4520 | 3.0874 | 2.8720 | 0.2714 ± 0.0008 | 0.2012 ± 0.0008 |
| 720 | adamw → adamw | 0.5457 | 3.2583 | 2.7998 | 0.3887 ± 0.0003 | 0.3381 ± 0.0018 |
| 720 | adamw → muon | 0.9039 | 3.3296 | 2.7817 | 0.4068 ± 0.0005 | 0.4093 ± 0.0031 |
| 720 | muon → adamw | 0.2728 | 3.1673 | 2.8045 | 0.3389 ± 0.0003 | 0.2811 ± 0.0022 |
| 720 | muon → muon | 0.4520 | 3.1815 | 2.7504 | 0.3930 ± 0.0006 | 0.2953 ± 0.0019 |

All 72 selected endpoint rows were cross-checked against the selection
mean D1 loss and the replay decomposition. F_route + F_fixed equals F
within numerical tolerance. Intermediate evaluation checkpoints retain
all-token hard routes and soft summaries, plus matched sampled logits
on D0/D1. Full intermediate weight and optimizer retention awaits storage.

## Study status

| E | Pretrained seeds | FT pilot range (SC / WT) | New pilot branch count |
|---:|---|---|---:|
| 1 | 42 | 60/240/960; 60/240/720 | 405 |
| 4 | 42 | 60/240/960; 60/240/720 | 414 |
| 8 | 42–44 | Original three horizons plus long extensions | — |
| 16 | 42 | 60/240/960; 60/240/720 | 414 |

The E8 results already establish the main matched-learning comparison.
The completed new-sparsity pilots permit a cross-sparsity comparison
using comparable original horizons and a common supported learning
range. The threshold choice and cross-E inference still require agreement.
The router balance, stability and replay analysis and any selected-LR
weight-retaining retraining also remain to be completed.

[Raw selected endpoints](../results/e16/final_grid/selected_endpoints.csv) ·
[Final analyses and coordinator state](../results/e16/final_grid/) ·
[Initial LR grid](sparsity_e16_initial_finetune_grid.md) ·
[Cross-sparsity pretraining](sparsity_pretraining_complete.md).
