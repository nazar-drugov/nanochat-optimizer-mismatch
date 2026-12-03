# E=8: completed three-pretraining-seed fine-tuning replication

**2026-12-03, 08:09 Eastern.** All E=8 selected-LR fine-tunes are complete: 360 endpoints across both datasets, all four optimizer pairs and five independently decayed horizons. The 48 newly required WikiText endpoints (seeds 43/44, horizons 1,920 and 3,200) completed with no divergence, and each W&B identity, saved step sequence and endpoint summary was verified against the authoritative result/config. The other sparsities remain in replication.

## Headline: minimum forgetting above fixed learning

Each entry is mean ± sample SD of **three pretraining-seed means**, after taking the minimum forgetting at learning ≥ target separately on each of the three paired FT-seed, horizon-ordered endpoint polylines per base. Rows denote pretraining optimizer; columns denote fine-tuning optimizer. No intermediate training points, extrapolation, or new LR fits are used. Values are nats/token.

### StarCoderData (ℓ₀ = 1.50)

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |

### WikiText-103 (ℓ₀ = 0.25)

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2053 ± 0.0034 | 0.2266 ± 0.0040 |
| Muon | 0.2423 ± 0.0017 | 0.1906 ± 0.0023 |

The mismatched arm forgets more in both rows in both datasets; all twelve paired pretraining-seed means of the mismatch contrast are positive (three bases × two directions × two datasets). This is evidence within the selected-LR protocol, not proof that router changes mediate the effect. The WikiText five-horizon extension changes **none of the 36 individual matched-learning minima** or their selected endpoints compared with the previous three-horizon comparison. The common three-base endpoint learning support is [1.31462, 1.70389] on StarCoderData and [0.16663, 0.37426] on WikiText, containing the agreed thresholds.

![Endpoint learning–forgetting curves, E=8, 3 × 3 seeds](../results/sparsity_finetuning_replication_e8/derived/e8_replicated_learning_forgetting.png)

## WikiText long-horizon behavior

Each cell reports mean learning / mean forgetting (nats/token); the complete endpoint summary includes SD and D0/D1 raw losses.

| Horizon (steps) | A→A | A→M | M→A | M→M |
|---:|---:|---:|---:|---:|
| 60 | 0.1622 / 0.0871 | 0.1639 / 0.1318 | 0.1350 / 0.0994 | 0.1558 / 0.1134 |
| 240 | 0.2715 / 0.2343 | 0.2816 / 0.2614 | 0.2279 / 0.2237 | 0.2720 / 0.2086 |
| 720 | 0.3889 / 0.3412 | 0.4062 / 0.3738 | 0.3365 / 0.3155 | 0.3915 / 0.3053 |
| 1,920 | 0.4031 / 0.2989 | 0.4044 / 0.3398 | 0.3770 / 0.3608 | 0.3853 / 0.2882 |
| 3,200 | 0.3933 / 0.3171 | 0.3855 / 0.2751 | 0.3680 / 0.2878 | 0.3741 / 0.3121 |

At the independently selected LR, **all 36/36** paired trajectories learn less at the 3,200-step endpoint than at 1,920 (not just a mean effect). Only 16/36 learn less at 1,920 than at 720; 18/36 learn less at 3,200 than at 720. The longer-horizon reversal is selective compared with 720, but consistent from 1,920 to 3,200; the curves must not be monotonized. It is a comparison of separately decayed runs, not proof that learning decreases within every run.

## Provenance and supporting evidence

- All 48 new endpoint branches: [raw records](../results/sparsity_finetuning_replication_e8/inputs/replicas.jsonl), [W&B identity and source digest](../results/sparsity_finetuning_replication_e8/derived/replica_wandb_provenance.csv), [W&B verification snapshot](../results/sparsity_finetuning_replication_e8/inputs/verified.json).
- Coordinator audited fixed LR reuse, selected bases, and paired evaluation/training identity: [1,920](../results/sparsity_finetuning_replication_e8/inputs/analysis-1920.json), [3,200](../results/sparsity_finetuning_replication_e8/inputs/analysis-3200.json). Both completed with zero divergence; no new sweeps.
- [All selected source endpoints](../results/sparsity_finetuning_replication_e8/derived/selected_endpoints.csv) (720 rows: 360 E8, 360 frozen seed-42 non-E8); [40 replicated E8 endpoint summaries, including raw D0/D1 loss means and SD](../results/sparsity_finetuning_replication_e8/derived/endpoint_summary.csv).
- [F 2×2 numerical cells](../results/sparsity_finetuning_replication_e8/derived/matched_cells.csv), [individual selection and interpolation provenance](../results/sparsity_finetuning_replication_e8/derived/matched_selections.csv), [paired comparisons](../results/sparsity_finetuning_replication_e8/derived/matched_per_seed.csv), [cohort support and coverage](../results/sparsity_finetuning_replication_e8/derived/coverage.csv).
- [Global checkpoint registry](../CHECKPOINTS.md); [versioned source hashes](../results/sparsity_finetuning_replication_e8/derived/provenance.json).
- Previous cross-sparsity snapshot: [December 2 endpoint report](endpoint_tradeoff_evidence_20261202.md).

**Next:** complete the same selected-LR grid for E1, E4 and E16, then compare the fully replicated common endpoint support, F 2×2 tables, and router/replay statistics across sparsities. Rich evaluation evidence remains available; full new FT weights and optimizer states were not retained under the agreed capacity policy.
