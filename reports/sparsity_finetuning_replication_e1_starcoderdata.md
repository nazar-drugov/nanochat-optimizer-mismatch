# Dense control (E=1): StarCoderData replication milestone

**2026-12-03, 14:03 Eastern.** All 180 StarCoderData selected-LR E1 endpoints are now available: the original 60 seed-42 endpoints plus 120 new seed-43/44 replicas. All new records were verified against the saved result/config, the W&B completion digests and histories, the registry, and the five fixed-LR coordinator analyses. No divergence. E1 WikiText remains in flight.

## Headline: forgetting at fixed endpoint learning (ℓ₀ = 1.50)

Rows are pretraining optimizers, columns fine-tuning optimizers. Each cell is the mean ± sample SD across three pretraining-seed means of the three FT-seed matched minima. For each seed, minimize forgetting subject to learning ≥ ℓ₀ on the horizon-ordered endpoint polyline; do not use intermediate checkpoints or extrapolate. Units: nats/token. Common support for E1 is [1.41357, 1.74067], jointly with E8 [1.41357, 1.70389].

### E=1, dense control

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6705 ± 0.0786 | 0.7920 ± 0.0059 |
| Muon | 0.9629 ± 0.0336 | 0.8595 ± 0.0017 |

### E=8, MoE reference

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |

**Mismatch is present even with no routing choice.** Both E1 mismatched cells are higher than their corresponding matched cells. The paired difference is positive for every base seed in both directions. This is a concrete control against interpreting router instability as a necessary cause of the mismatch effect. The E1 replay component is structurally zero; all measured E1 source records enforce that identity.

The mismatch gap is larger in the E8 MoE for the Muon-pretrained direction (0.2591 versus 0.1034 nats/token), and somewhat larger for the AdamW-pretrained direction (0.1575 versus 0.1215). These are descriptive comparisons of independently tuned models, not an LR-independent causal effect of sparsity. Wait for E4 and E16 before making a scaling claim.

![StarCoderData endpoint learning–forgetting tradeoff for the dense control and E8](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/dense_vs_e8_endpoint_tradeoff.png)

## Raw endpoint summaries, E1

Each entry is mean learning / mean forgetting across the three base means, nats/token. All runs use the original independently selected seed-42 LR for their dataset, pair and horizon.

| Steps | A→A | A→M | M→A | M→M |
|---:|---:|---:|---:|---:|
| 60 | 1.2952 / 0.4119 | 1.3418 / 0.8012 | 1.0698 / 0.5297 | 1.2981 / 0.8811 |
| 240 | 1.5614 / 0.7489 | 1.5868 / 0.7969 | 1.4066 / 0.9042 | 1.5388 / 0.8622 |
| 960 | 1.7351 / 1.2566 | 1.7602 / 1.2771 | 1.6351 / 1.0434 | 1.7076 / 1.3002 |
| 1,920 | 1.8052 / 1.4388 | 1.8292 / 1.4406 | 1.7174 / 1.6858 | 1.7736 / 1.4572 |
| 3,200 | 1.8511 / 1.5097 | 1.8740 / 1.5093 | 1.7722 / 1.6826 | 1.8165 / 1.1013 |

## Evidence and provenance

- [Raw new E1 source records](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/replicas.jsonl), [W&B source digests](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/verified.json), [verified source paths](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/replica_wandb_provenance.csv).
- Coordinator fixed-LR audits: [60](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/analysis-60.json), [240](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/analysis-240.json), [960](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/analysis-960.json), [1,920](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/analysis-1920.json), [3,200](../results/sparsity_finetuning_replication_e1_starcoderdata/inputs/analysis-3200.json).
- [Selected endpoints](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/selected_endpoints.csv) (840 records, including the 120 new E1 and 48 previously verified E8); [60 complete-cohort endpoint summaries](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/endpoint_summary.csv) with D0/D1 loss means and SD.
- [Headline cells](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/matched_cells.csv), [per-seed selected vertices/crossings](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/matched_selections.csv), [paired contrasts](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/matched_per_seed.csv), [support and complete cohort coverage](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/coverage.csv).
- [Input provenance hashes](../results/sparsity_finetuning_replication_e1_starcoderdata/derived/provenance.json); [checkpoint registry](../CHECKPOINTS.md); [E8 milestone report](sparsity_finetuning_replication_e8.md).

**Next:** finish E1 WikiText and E4/E16 both datasets, then assess whether the fully replicated mismatch pattern changes systematically with sparsity and how balance, instability, and replay relate to the residual. The E1 dense effect is already present without a router-mediated component.
