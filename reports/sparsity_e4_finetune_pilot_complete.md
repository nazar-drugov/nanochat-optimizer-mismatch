# E=4 fine-tuning pilot complete

**2026-11-28, 20:22 Eastern.** The seed-42 pilot finished at 19:40. All
414 branches completed with all 414 histories in W&B. All 24 dataset ×
horizon × optimizer-pair choices have interior LR winners, with zero
divergent runs. The last extension bracketed the 2× winners for the three
remaining StarCoderData cells.

## Selected endpoints

Losses, learning and forgetting are in nats/token. Learning and forgetting
are mean ± sample SD across the three FT seeds on one pretraining base.
Matrix LR is shown in units of 10^-3. Loss columns are means.

### StarCoderData

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 1.2803 | 3.2785 | 1.5902 | 1.2537 ± 0.0008 | 0.3123 ± 0.0138 |
| 60 | adamw → muon | 1.7587 | 3.3701 | 1.5935 | 1.2504 ± 0.0029 | 0.4039 ± 0.0091 |
| 60 | muon → adamw | 0.3201 | 3.2722 | 1.6971 | 1.0883 ± 0.0063 | 0.3421 ± 0.0188 |
| 60 | muon → muon | 1.7587 | 3.6371 | 1.5622 | 1.2232 ± 0.0029 | 0.7070 ± 0.0490 |
| 240 | adamw → adamw | 1.2803 | 3.6231 | 1.3337 | 1.5102 ± 0.0005 | 0.6569 ± 0.0045 |
| 240 | adamw → muon | 1.7587 | 3.7999 | 1.3146 | 1.5293 ± 0.0008 | 0.8337 ± 0.0083 |
| 240 | muon → adamw | 0.6401 | 3.7611 | 1.3922 | 1.3932 ± 0.0021 | 0.8310 ± 0.0151 |
| 240 | muon → muon | 0.8793 | 3.5745 | 1.2998 | 1.4856 ± 0.0009 | 0.6445 ± 0.0062 |
| 960 | adamw → adamw | 1.2803 | 4.1020 | 1.1558 | 1.6881 ± 0.0016 | 1.1358 ± 0.0131 |
| 960 | adamw → muon | 0.8793 | 3.7644 | 1.1330 | 1.7109 ± 0.0010 | 0.7982 ± 0.0086 |
| 960 | muon → adamw | 0.6401 | 4.0850 | 1.1857 | 1.5997 ± 0.0004 | 1.1550 ± 0.0154 |
| 960 | muon → muon | 0.8793 | 4.0101 | 1.1178 | 1.6676 ± 0.0005 | 1.0800 ± 0.0182 |

### WikiText-103

| Steps | Pretrain → FT | LR × 10³ | D0 NLL | D1 NLL | Learning | Forgetting |
|---:|---|---:|---:|---:|---:|---:|
| 60 | adamw → adamw | 0.3201 | 3.0558 | 3.0689 | 0.1653 ± 0.0018 | 0.0896 ± 0.0019 |
| 60 | adamw → muon | 0.8793 | 3.1093 | 3.0663 | 0.1679 ± 0.0022 | 0.1431 ± 0.0023 |
| 60 | muon → adamw | 0.1600 | 3.0423 | 3.0578 | 0.1342 ± 0.0023 | 0.1122 ± 0.0001 |
| 60 | muon → muon | 0.4397 | 3.0616 | 3.0324 | 0.1596 ± 0.0019 | 0.1315 ± 0.0007 |
| 240 | adamw → adamw | 0.6401 | 3.1962 | 2.9577 | 0.2765 ± 0.0005 | 0.2300 ± 0.0021 |
| 240 | adamw → muon | 0.8793 | 3.2337 | 2.9490 | 0.2852 ± 0.0008 | 0.2675 ± 0.0009 |
| 240 | muon → adamw | 0.1600 | 3.0959 | 2.9649 | 0.2271 ± 0.0007 | 0.1658 ± 0.0015 |
| 240 | muon → muon | 0.4397 | 3.1924 | 2.9171 | 0.2749 ± 0.0007 | 0.2623 ± 0.0047 |
| 720 | adamw → adamw | 0.6401 | 3.2976 | 2.8422 | 0.3920 ± 0.0007 | 0.3314 ± 0.0012 |
| 720 | adamw → muon | 0.8793 | 3.3413 | 2.8273 | 0.4069 ± 0.0009 | 0.3751 ± 0.0049 |
| 720 | muon → adamw | 0.3201 | 3.2558 | 2.8607 | 0.3313 ± 0.0007 | 0.3257 ± 0.0044 |
| 720 | muon → muon | 0.4397 | 3.2789 | 2.8001 | 0.3919 ± 0.0002 | 0.3489 ± 0.0022 |

The seed-level CSV includes the outcome of replay and its fixed-route term.
At every selected endpoint the two terms sum to observed forgetting. The
pilot retains rich hard-route and soft-router evaluation evidence at the
measured intermediate steps, with the paired 8,192-token sample on D0/D1.
Selected endpoints have different levels of learning. To compare across
optimizers or E, establish the common learning range and run the agreed
matched-learning analysis.

[Raw selected endpoints](../results/e4/final_grid/selected_endpoints.csv) ·
[Final horizon analyses and workflow state](../results/e4/final_grid/) ·
[Earlier LR grids](sparsity_e4_initial_finetune_grid.md).
