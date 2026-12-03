# E=4: StarCoderData three-base replication milestone

**2026-12-03, 16:32 Eastern.** All 180 selected-LR E4 StarCoderData endpoints are complete: 60 earlier seed-42 endpoints plus 120 new seed-43/44 replicas. Every new record passed its saved result/config, W&B history/digest, checkpoint registry and five fixed-LR paired-data coordinator audits. No divergence. E4 WikiText is queued. E1 and E8 StarCoderData, and E8 WikiText, are already complete.

## Headline: minimum forgetting above ℓ₀ = 1.50

Pretraining optimizers are rows; fine-tuning optimizers are columns. Entries are mean ± sample SD across three pretraining-seed means, after minimizing forgetting above the fixed learning threshold on each FT seed’s five-horizon endpoint polyline. Units: nats/token. E4 common support is [1.29747, 1.73251]; joint E1/E4/E8 support [1.41357, 1.70389]. No intermediate checkpoints or extrapolation.

### E=1, dense control

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6705 ± 0.0786 | 0.7920 ± 0.0059 |
| Muon | 0.9629 ± 0.0336 | 0.8595 ± 0.0017 |

### E=4

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6518 ± 0.0158 | 0.7872 ± 0.0201 |
| Muon | 0.9492 ± 0.0445 | 0.6621 ± 0.0161 |

### E=8

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |

Mismatch remains present for E4 in both directions in all three pretraining seeds. The paired mean gap for AdamW-pretrained models increases from .1215 (E1) to .1355 (E4) to .1575 (E8); for Muon-pretrained models it increases from .1034 (E1) to .2871 (E4), then declines to .2591 (E8). **The latter pattern is not monotone in expert count.** Dense mismatch rules out router-mediated forgetting as a necessary explanation. The relative size of the mismatch effect across experts is descriptive: uncertainty is substantial in some cells, models have independently selected LRs, and the E16 comparison is still incomplete.

![Endpoint learning–forgetting curves by sparsity, StarCoderData](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/e1_e4_e8_endpoint_tradeoff.png)

## Raw E4 endpoint summaries

Each cell is mean learning / mean forgetting across three base means (nats/token). All new replica LRs equal their seed-42 winner.

| Steps | A→A | A→M | M→A | M→M |
|---:|---:|---:|---:|---:|
| 60 | 1.2542 / 0.3093 | 1.2593 / 0.3863 | 1.1323 / 0.3447 | 1.2636 / 0.6501 |
| 240 | 1.5075 / 0.6604 | 1.5262 / 0.8361 | 1.4266 / 0.8272 | 1.5153 / 0.6536 |
| 960 | 1.6830 / 1.1415 | 1.7056 / 0.8051 | 1.6281 / 1.1697 | 1.6948 / 1.0956 |
| 1,920 | 1.7563 / 0.8507 | 1.7809 / 0.9699 | 1.7084 / 1.3066 | 1.7654 / 1.2736 |
| 3,200 | 1.8063 / 0.9951 | 1.8295 / 1.1354 | 1.7610 / 1.4337 | 1.8099 / 1.4565 |

## Evidence

- [120 new E4 source records](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/replicas.jsonl), [W&B verification](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/verified.json), [verified run identities](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/replica_wandb_provenance.csv).
- Coordinator fixed-LR audits: [60](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/analysis-60.json), [240](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/analysis-240.json), [960](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/analysis-960.json), [1,920](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/analysis-1920.json), [3,200](../results/sparsity_finetuning_replication_e4_starcoderdata/inputs/analysis-3200.json).
- [960 selected endpoints, including completed cohorts only for new replicas](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/selected_endpoints.csv), [80 complete-cohort endpoint summaries](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/endpoint_summary.csv), including D0/D1 losses and SD.
- [F cells](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/matched_cells.csv), [paired contrasts](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/matched_per_seed.csv), [seed-specific minima and interpolation provenance](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/matched_selections.csv), [coverage and support](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/coverage.csv).
- [Input hashes](../results/sparsity_finetuning_replication_e4_starcoderdata/derived/provenance.json); [global registry](../CHECKPOINTS.md); [E1 StarCoderData milestone](sparsity_finetuning_replication_e1_starcoderdata.md), [E8 milestone](sparsity_finetuning_replication_e8.md).

**Next:** E16 StarCoderData and E1/E4/E16 WikiText replication, followed by the cross-sparsity router mechanism comparison on the available rich evaluation data.
