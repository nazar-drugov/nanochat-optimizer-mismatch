# Complete three-base learning–forgetting endpoint evidence

**2026-12-04.** All four sparsities, both pretraining optimizers, three pretraining seeds (42–44), two fine-tuning optimizers and datasets, five horizons per dataset and three paired FT seeds are represented. There are 24 pretrained bases and 1,440 selected-LR fine-tuning endpoints (180 per dataset per sparsity), including 768 new replication endpoints. All replication jobs and their coordinators finished successfully; saved results, selected LR and base identity, source/registry paths and W&B histories were audited. No extra LR sweep was performed for seeds 43/44.

## Headline: F(ℓ₀), minimum forgetting above a fixed learning threshold

The endpoint estimand connects the five separately decayed final checkpoints for each optimizer pair, base and FT seed in horizon order. On every segment or vertex, minimize forgetting subject to learning ≥ ℓ₀; interpolate only within the curve, never extrapolate. Minimize per FT seed, average three FT seeds within each pretrained base, then average the three base means. Error bars are sample SD across **independent pretraining-seed means**, not SD across nine pseudo-independent runs. The plots connect mean endpoint coordinates; their intersections with the threshold need not equal the mean of the separately minimized seed curves. All values are loss differences in nats/token. We retain the agreed ℓ₀ = 1.50 for StarCoderData and 0.25 for WikiText-103; they are interior to the common support of all 144 curves per dataset.

### StarCoderData — ℓ₀=1.5
Common learning support [1.4136, 1.7039]. Rows: pretraining optimizer. Columns: FT optimizer.

**E=1**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6705 ± 0.0786 | 0.7920 ± 0.0059 |
| Muon | 0.9629 ± 0.0336 | 0.8595 ± 0.0017 |

**E=4**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6518 ± 0.0158 | 0.7872 ± 0.0201 |
| Muon | 0.9492 ± 0.0445 | 0.6621 ± 0.0161 |

**E=8**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |

**E=16**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6661 ± 0.0920 | 0.8674 ± 0.0454 |
| Muon | 0.7751 ± 0.0179 | 0.6755 ± 0.0054 |

![StarCoderData endpoint trade-off](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_starcoderdata.png)

### WikiText-103 — ℓ₀=0.25
Common learning support [0.1728, 0.3679]. Rows: pretraining optimizer. Columns: FT optimizer.

**E=1**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2165 ± 0.0030 | 0.2511 ± 0.0099 |
| Muon | 0.2598 ± 0.0071 | 0.2559 ± 0.0108 |

**E=4**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.1943 ± 0.0022 | 0.2320 ± 0.0034 |
| Muon | 0.1953 ± 0.0050 | 0.2064 ± 0.0240 |

**E=8**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2053 ± 0.0034 | 0.2266 ± 0.0040 |
| Muon | 0.2423 ± 0.0017 | 0.1906 ± 0.0023 |

**E=16**

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2040 ± 0.0146 | 0.2587 ± 0.0101 |
| Muon | 0.2161 ± 0.0061 | 0.1863 ± 0.0049 |

![WikiText-103 endpoint trade-off](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_wikitext103.png)

![Matched forgetting across sparsities](../results/replicated_endpoint_evidence/derived/matched_forgetting_by_sparsity.png)

## Interpretation

StarCoderData demonstrates a mismatch-associated forgetting cost in every one of the 24 paired base-level comparisons (4 E × 2 PT optimizers × 3 bases), including the routing-free dense control. AdamW-pretrained mean mismatch gaps increase descriptively from E1 to E16, whereas Muon-pretrained gaps peak at E4 (0.2871) and fall to 0.0996 at E16. Thus routing is **not necessary** for mismatch, and there is no single monotonic sparsity law.

WikiText is much less uniform. The AdamW-pretrained gaps are positive in all 12 paired base comparisons. The Muon-pretrained E1 gap is small (0.0039) with mixed signs; E4 reverses on average (−0.0112) with two negative bases and one positive. E8 and E16 show positive gaps on all three bases. The reversal is not noise to discard: it limits any general claim about mismatch. These are descriptive paired estimates; with three independent pretrained bases per cell, an exact two-sided sign test has minimum attainable p=0.25. No significance claims are based on treating FT seeds or tokens as independent models.

### Paired differences (secondary to the F cells)

Mismatch minus matched F, mean ± SD of three paired base means; positive means mismatch forgets more. Base-level differences are computed before averaging.

| Dataset | E | AdamW PT | Muon PT | AdamW positive bases | Muon positive bases |
|---|---:|---:|---:|---:|---:|
| StarCoderData | 1 | +0.1215 ± 0.0730 | +0.1034 ± 0.0352 | 3/3 | 3/3 |
| StarCoderData | 4 | +0.1355 ± 0.0104 | +0.2871 ± 0.0344 | 3/3 | 3/3 |
| StarCoderData | 8 | +0.1575 ± 0.0385 | +0.2591 ± 0.0242 | 3/3 | 3/3 |
| StarCoderData | 16 | +0.2013 ± 0.0566 | +0.0996 ± 0.0153 | 3/3 | 3/3 |
| WikiText-103 | 1 | +0.0346 ± 0.0072 | +0.0039 ± 0.0076 | 3/3 | 2/3 |
| WikiText-103 | 4 | +0.0376 ± 0.0040 | -0.0112 ± 0.0194 | 3/3 | 1/3 |
| WikiText-103 | 8 | +0.0213 ± 0.0020 | +0.0518 ± 0.0030 | 3/3 | 3/3 |
| WikiText-103 | 16 | +0.0546 ± 0.0058 | +0.0298 ± 0.0028 | 3/3 | 3/3 |

## Long-horizon learning is dataset dependent

The endpoint curves turn back along the learning axis on WikiText; this is a real independently decayed endpoint pattern, not an ordering error or evidence that each within-run trajectory reverses. Every StarCoderData curve learns more at 3,200 than 1,920. WikiText mostly learns less, including every E8 and E16 trajectory. The comparison holds LR selection fixed by the same seed-42 rule at each horizon, not a single LR shared between horizons.

| Dataset | E | Pairs with lower learning at 3,200 vs 1,920 | Mean learning change (3,200 − 1,920) |
|---|---:|---:|---:|
| StarCoderData | 1 | 0/36 | +0.0471 |
| StarCoderData | 4 | 0/36 | +0.0489 |
| StarCoderData | 8 | 0/36 | +0.0494 |
| StarCoderData | 16 | 0/36 | +0.0471 |
| WikiText-103 | 1 | 27/36 | -0.0064 |
| WikiText-103 | 4 | 33/36 | -0.0085 |
| WikiText-103 | 8 | 36/36 | -0.0122 |
| WikiText-103 | 16 | 36/36 | -0.0118 |

## Scope and limitations

- The learning threshold is fixed within each dataset, not across datasets. The five endpoints have different training lengths and separately decayed schedules; within-run minimum forgetting is a different estimand using the agreed lower thresholds (1.00 / 0.12).
- The LR winner is selected using the seed-42 D1 endpoint mean for each architecture × PT optimizer × FT optimizer × dataset × horizon, then reused for seeds 43/44. These are conditional results under that selection protocol; no unbiased final test-set performance claim is made.
- D0 measures the held-out pretraining distribution; D1 is the fine-tuning evaluation distribution used for LR selection. The raw tables contain cross-entropy losses, not top-1 accuracy (not recorded for these runs).
- The E1 control disables router losses and has no meaningful routing changes. Observed E effects combine architectural and optimization differences; endpoint curves alone cannot establish router causality. Full-cohort router correlations, adjacent-checkpoint dynamics, per-token/per-expert statistics, and same-model replay are the next analysis stage.

## Supporting evidence

- [All 1,440 raw endpoint records with absolute D0/D1 losses, learning, forgetting and LR](../results/replicated_endpoint_evidence/derived/selected_endpoints.csv).
- [160 endpoint means and SDs](../results/replicated_endpoint_evidence/derived/endpoint_summary.csv), [32 headline F cells](../results/replicated_endpoint_evidence/derived/matched_cells.csv), [288 individual minimum selections](../results/replicated_endpoint_evidence/derived/matched_selections.csv), [144 paired differences](../results/replicated_endpoint_evidence/derived/matched_per_seed.csv), [common support by cohort](../results/replicated_endpoint_evidence/derived/coverage.csv).
- [Source hashes and audit provenance](../results/replicated_endpoint_evidence/derived/provenance.json), [verified W&B replica digests](../results/replicated_endpoint_evidence/derived/replica_wandb_provenance.csv), [checkpoint registry](../CHECKPOINTS.md), [pretraining comparison](cross_sparsity_pretraining_replication.md).
- [Seed-42 pilot report](endpoint_tradeoff_evidence_20261202.md), [cross-account provenance](sparsity_finetuning_replication_e16_wikitext_nazar.md), [earlier mechanism evidence (partial cohort)](router_mechanism_evidence.md).
