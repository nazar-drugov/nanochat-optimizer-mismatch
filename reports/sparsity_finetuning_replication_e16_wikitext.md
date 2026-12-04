# E16 complete: replicated WikiText endpoint comparison

**2026-12-04, 08:32 Eastern.** All 360 E16 selected-LR endpoints across both datasets are complete. On WikiText, the original 60 seed42 endpoints plus 60 HGO seed43 and 60 Nazar seed44 endpoints passed all five joint fixed-LR/data-identity coordinator audits, exact source/registry/W&B verification and scheduler accounting. No divergence. E8 is also fully replicated; E1/E4 WikiText seed44 are still in progress.

## Headline: minimum forgetting above ℓ₀ = 0.25

Rows are pretraining optimizers; columns fine-tuning optimizers. Each entry is mean ± sample SD across the three independent pretraining-seed means of the three FT-seed endpoint minima. Each seed curve connects five separately decayed horizons; no intermediate checkpoints or extrapolation. Values are nats/token. Joint E8/E16 learning support [0.16663, 0.36792]; both cohorts support the threshold.

### E=8

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2053 ± 0.0034 | 0.2266 ± 0.0040 |
| Muon | 0.2423 ± 0.0017 | 0.1906 ± 0.0023 |

### E=16

| Pretrain ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2040 ± 0.0146 | 0.2587 ± 0.0101 |
| Muon | 0.2161 ± 0.0061 | 0.1863 ± 0.0049 |

Both E16 mismatched arms have higher F than the corresponding matched arms, in every one of the six paired base means. The direction of the gap changes in relative size between E8 and E16: AdamW-pretrained gap is .0213 vs .0546, Muon-pretrained gap .0518 vs .0298. These are descriptive comparisons, not a monotonic sparsity law or a router causal attribution. All 36 E16 individual ℓ₀=.25 minima use vertices/crossings at the first three horizons, so the long horizons do not alter the matched-threshold result.

![WikiText endpoint curves for E8 and E16](../results/sparsity_finetuning_replication_e16_wikitext/derived/e8_e16_wikitext_endpoint_tradeoff.png)

## WikiText long training, E16

Each entry reports mean learning / mean forgetting across three pretraining-seed means, in nats/token. Full SDs and D0/D1 raw losses are in the linked table.

| Steps | A→A | A→M | M→A | M→M |
|---:|---:|---:|---:|---:|
| 60 | 0.1614 / 0.0793 | 0.1618 / 0.1441 | 0.1345 / 0.0885 | 0.1552 / 0.1102 |
| 240 | 0.2694 / 0.2308 | 0.2776 / 0.2944 | 0.2307 / 0.2005 | 0.2718 / 0.2037 |
| 720 | 0.3856 / 0.3416 | 0.4042 / 0.4134 | 0.3383 / 0.2870 | 0.3934 / 0.3034 |
| 1,920 | 0.3932 / 0.3133 | 0.3896 / 0.2878 | 0.3708 / 0.3425 | 0.3757 / 0.3019 |
| 3,200 | 0.3822 / 0.3337 | 0.3811 / 0.3080 | 0.3586 / 0.2807 | 0.3601 / 0.3301 |

**All 36/36 E16 paired endpoints learn less at 3,200 than at 1,920**, matching the previously replicated E8 pattern. This is an independently decayed endpoint comparison, not evidence that every within-run trajectory declines. Longer training and LR retuning do not guarantee monotonically greater learning on this corpus.

## Evidence

- [HGO seed43 source records](../results/sparsity_finetuning_replication_e16_wikitext/inputs/replicas.jsonl), [Nazar seed44 source records](../results/sparsity_finetuning_replication_e16_wikitext_nazar/replicas.jsonl), [cross-account audit](sparsity_finetuning_replication_e16_wikitext_nazar.md).
- Joint fixed-LR audits: [60](../results/sparsity_finetuning_replication_e16_wikitext/inputs/analysis-60.json), [240](../results/sparsity_finetuning_replication_e16_wikitext/inputs/analysis-240.json), [720](../results/sparsity_finetuning_replication_e16_wikitext/inputs/analysis-720.json), [1,920](../results/sparsity_finetuning_replication_e16_wikitext/inputs/analysis-1920.json), [3,200](../results/sparsity_finetuning_replication_e16_wikitext/inputs/analysis-3200.json).
- [All 1,200 selected source endpoints](../results/sparsity_finetuning_replication_e16_wikitext/derived/selected_endpoints.csv), [120 complete-cohort endpoint summaries with raw D0/D1 loss and SD](../results/sparsity_finetuning_replication_e16_wikitext/derived/endpoint_summary.csv).
- [F cells](../results/sparsity_finetuning_replication_e16_wikitext/derived/matched_cells.csv), [matched seed selections](../results/sparsity_finetuning_replication_e16_wikitext/derived/matched_selections.csv), [paired contrasts](../results/sparsity_finetuning_replication_e16_wikitext/derived/matched_per_seed.csv), [support](../results/sparsity_finetuning_replication_e16_wikitext/derived/coverage.csv), [source hashes](../results/sparsity_finetuning_replication_e16_wikitext/derived/provenance.json), [global registry](../CHECKPOINTS.md).

**Next:** complete E1/E4 WikiText seed44, then full cross-sparsity matched-learning and router mechanism comparisons on the three-base cohorts.
