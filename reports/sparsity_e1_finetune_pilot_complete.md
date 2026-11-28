# Dense-control E=1 fine-tuning pilot complete

**2026-11-28, 18:22 Eastern.** The seed-42 pilot finished at 18:11. All
405 branches completed with all 405 histories in W&B. The eight initial jobs
and both LR extension rounds finished successfully. All 24
dataset × horizon × optimizer-pair choices bracket their LR optima. The
4× trials left the 2× winners intact for both 60-step StarCoderData Muon-FT cells.

## Selected endpoints

Losses, learning and forgetting are in nats/token. Learning and forgetting
are mean ± sample SD across the three FT seeds on the same pretrained base.
Matrix LR is shown in units of 10^-3. Loss columns are means.

### StarCoderData

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 1.6869 | 3.3990 | 1.5883 | 1.2703 ± 0.0052 | 0.3961 ± 0.0194 |
| 60 | adamw → muon | 3.5431 | 3.8088 | 1.5405 | 1.3181 ± 0.0059 | 0.8058 ± 0.0446 |
| 60 | muon → adamw | 0.4217 | 3.5077 | 1.7407 | 1.0430 ± 0.0076 | 0.5269 ± 0.0390 |
| 60 | muon → muon | 3.5431 | 3.9064 | 1.5218 | 1.2619 ± 0.0068 | 0.9256 ± 0.0548 |
| 240 | adamw → adamw | 1.6869 | 3.7424 | 1.3189 | 1.5397 ± 0.0016 | 0.7395 ± 0.0155 |
| 240 | adamw → muon | 1.7716 | 3.7992 | 1.2927 | 1.5658 ± 0.0007 | 0.7963 ± 0.0155 |
| 240 | muon → adamw | 0.8435 | 3.8392 | 1.4030 | 1.3807 ± 0.0030 | 0.8584 ± 0.0165 |
| 240 | muon → muon | 1.7716 | 3.8423 | 1.2778 | 1.5059 ± 0.0012 | 0.8614 ± 0.0048 |
| 960 | adamw → adamw | 1.6869 | 4.2554 | 1.1434 | 1.7152 ± 0.0025 | 1.2525 ± 0.0173 |
| 960 | adamw → muon | 1.7716 | 4.2754 | 1.1187 | 1.7398 ± 0.0013 | 1.2725 ± 0.0081 |
| 960 | muon → adamw | 0.8435 | 3.9637 | 1.1789 | 1.6048 ± 0.0008 | 0.9829 ± 0.0174 |
| 960 | muon → muon | 1.7716 | 4.2343 | 1.1091 | 1.6746 ± 0.0011 | 1.2535 ± 0.0148 |

### WikiText-103

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 0.4217 | 3.1088 | 3.1001 | 0.1676 ± 0.0018 | 0.1059 ± 0.0020 |
| 60 | adamw → muon | 0.8858 | 3.1835 | 3.0997 | 0.1680 ± 0.0021 | 0.1806 ± 0.0021 |
| 60 | muon → adamw | 0.2109 | 3.0887 | 3.1238 | 0.1176 ± 0.0005 | 0.1078 ± 0.0020 |
| 60 | muon → muon | 0.8858 | 3.1665 | 3.0800 | 0.1613 ± 0.0018 | 0.1857 ± 0.0023 |
| 240 | adamw → adamw | 0.8435 | 3.2546 | 2.9904 | 0.2773 ± 0.0009 | 0.2517 ± 0.0019 |
| 240 | adamw → muon | 0.8858 | 3.2858 | 2.9818 | 0.2859 ± 0.0010 | 0.2829 ± 0.0026 |
| 240 | muon → adamw | 0.4217 | 3.1811 | 3.0206 | 0.2208 ± 0.0001 | 0.2003 ± 0.0014 |
| 240 | muon → muon | 0.8858 | 3.2658 | 2.9651 | 0.2762 ± 0.0005 | 0.2850 ± 0.0022 |
| 720 | adamw → adamw | 0.8435 | 3.3543 | 2.8784 | 0.3892 ± 0.0004 | 0.3513 ± 0.0021 |
| 720 | adamw → muon | 0.8858 | 3.3745 | 2.8655 | 0.4022 ± 0.0003 | 0.3716 ± 0.0037 |
| 720 | muon → adamw | 0.8435 | 3.3957 | 2.9117 | 0.3296 ± 0.0005 | 0.4148 ± 0.0070 |
| 720 | muon → muon | 0.8858 | 3.3573 | 2.8510 | 0.3903 ± 0.0003 | 0.3765 ± 0.0022 |

Route replay is an identity at E=1. The recorded replay contribution is exactly
zero at all 72 selected endpoints, and every selected endpoint's forgetting
equals its fixed-route term. This checks the intended dense intervention control.

Learning differs by optimizer pair at individual lengths. These endpoints
are inputs to a matched-learning comparison. For example, the smallest
selected 60-step WikiText endpoint learning across cells/seeds is 0.11724.
Check common support before adopting the E=8 within-run target of 0.12
in a cross-sparsity analysis.

[Raw selected endpoints](../results/e1/final_grid/selected_endpoints.csv) ·
[Final horizon analyses and workflow state](../results/e1/final_grid/) ·
[Earlier LR grids](sparsity_e1_initial_finetune_grid.md).
