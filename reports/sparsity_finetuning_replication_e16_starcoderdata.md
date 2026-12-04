# Complete cross-sparsity StarCoderData endpoint replication

**2026-12-03, 22:11 Eastern.** StarCoderData is now fully replicated for all four sparsities: 720 selected-LR endpoints, with three independent pretraining seeds and three FT seeds per base, four optimizer pairs and five separately decayed horizons. The last 120 E16 replicas were verified against source records, W&B, the registry and all five fixed-LR coordinator audits, with no divergence. WikiText remains partially replicated (E8 complete).

## Headline: F(ℓ₀) at ℓ₀ = 1.50

Rows are pretraining optimizer; columns are fine-tuning optimizer. Each entry is mean ± sample SD across three pretraining-seed means of the three FT-seed endpoint minima. The estimand is minimum forgetting subject to learning ≥ ℓ₀ on each horizon-ordered endpoint polyline. Units are nats/token. No within-run checkpoints or extrapolation. The common learning support across all four sparsities and all 144 paired trajectories is **[1.41357, 1.70389]**.

### E=1 (dense control)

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

### E=16

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6661 ± 0.0920 | 0.8674 ± 0.0454 |
| Muon | 0.7751 ± 0.0179 | 0.6755 ± 0.0054 |

![Matched forgetting across all four sparsities](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/all_sparsities_starcoderdata_matched_forgetting.png)

## Interpretation

**Mismatch is robust in StarCoderData, but its size does not scale uniformly with sparsity.** Both mismatched arms forget more than their matched partners in every one of the 24 paired pretraining-seed means (four E × two directions × three bases). The dense control has a mismatch effect even though routing choice is absent (replay contribution is structurally zero). Thus router effects cannot be necessary for the phenomenon.

The following secondary table reports the paired mismatch-minus-match gap, mean ± SD across the three base means. It is secondary to the headline F tables and not a causal measure of expert count.

| E | AdamW-pretrained | Muon-pretrained |
|---:|---:|---:|
| 1 | 0.1215 ± 0.0730 | 0.1034 ± 0.0352 |
| 4 | 0.1355 ± 0.0104 | 0.2871 ± 0.0344 |
| 8 | 0.1575 ± 0.0385 | 0.2591 ± 0.0242 |
| 16 | 0.2013 ± 0.0566 | 0.0996 ± 0.0153 |

The AdamW-pretrained gap increases descriptively as E grows; the Muon-pretrained gap peaks at E4 and falls at E16 to roughly its dense-control size. Do not claim a monotone sparsity dependence of mismatch in both directions. Independently selected LRs and the changing model architecture are part of this protocol; this is not a controlled LR-independent causal effect of expert count. Sparse-router mechanism attribution requires the separate replay and association analysis.

![Complete endpoint curves for all experts](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/all_sparsities_starcoderdata_endpoint_tradeoff.png)

## Raw E16 endpoint summaries

Each entry is mean learning / mean forgetting (nats/token), averaged over pretraining-seed means. The exact seed42 winner is reused in all three base seeds. Full data with SD and D0/D1 raw losses are linked below.

| Steps | A→A | A→M | M→A | M→M |
|---:|---:|---:|---:|---:|
| 60 | 1.2567 / 0.2878 | 1.2625 / 0.4138 | 1.1658 / 0.4952 | 1.2719 / 0.6482 |
| 240 | 1.5056 / 0.6575 | 1.5256 / 0.9892 | 1.4562 / 0.7055 | 1.5234 / 0.6788 |
| 960 | 1.6775 / 1.1498 | 1.7114 / 0.8853 | 1.6505 / 1.0162 | 1.7071 / 1.1424 |
| 1,920 | 1.7475 / 0.8487 | 1.7844 / 1.0671 | 1.7314 / 1.1466 | 1.7801 / 1.3189 |
| 3,200 | 1.7883 / 1.0314 | 1.8303 / 1.2346 | 1.7850 / 1.2878 | 1.8281 / 1.4542 |

## Evidence

- [120 E16 source records](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/replicas.jsonl), [W&B verification cache projection](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/verified.json), [validated run IDs and paths](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/replica_wandb_provenance.csv).
- E16 fixed-LR audits: [60](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/analysis-60.json), [240](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/analysis-240.json), [960](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/analysis-960.json), [1,920](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/analysis-1920.json), [3,200](../results/sparsity_finetuning_replication_e16_starcoderdata/inputs/analysis-3200.json).
- [1,080 selected endpoints](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/selected_endpoints.csv), including the 720 complete StarCoderData endpoints and all available original/E8 WikiText selected endpoints, [100 complete-cohort summaries](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/endpoint_summary.csv) with raw losses/SD.
- [F cells](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/matched_cells.csv), [paired seed rows](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/matched_per_seed.csv), [selection provenance](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/matched_selections.csv), [support](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/coverage.csv), [input hashes](../results/sparsity_finetuning_replication_e16_starcoderdata/derived/provenance.json).
- [Global registry](../CHECKPOINTS.md), [previous E4 milestone](sparsity_finetuning_replication_e4_starcoderdata.md), [pretraining comparison](cross_sparsity_pretraining_replication.md).

**Remaining:** WikiText E1/4/16 replicas and full three-base router stability/balance/replay analysis. Nazar now owns the E16 WikiText seed44 wave, with unchanged training recipe, pinned source and disjoint run identity. The HGO coordinator is gated on his external results.
