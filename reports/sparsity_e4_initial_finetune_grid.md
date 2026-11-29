# E=4 initial fine-tuning grid

**2026-11-28, 17:49 Eastern.** Pretraining seed 42, fine-tuning seeds 1–3.
All 360 branches of the initial five-rate grid completed successfully and
all 360 were verified in W&B. Each horizon analysis has 60 records and
zero divergent runs.

## Provisional endpoint LR selections

Matrix LRs are in units of 10^-3 with their mean D1 NLL in parentheses.
An asterisk marks an upper-edge winner.

### starcoderdata

| Pretrain → fine-tune | 60 | 240 | 960 |
|---|---:|---:|---:|
| adamw → adamw | 1.2803 (1.59024) * | 1.2803 (1.33375) * | 1.2803 (1.15579) * |
| adamw → muon | 0.8793 (1.65574) * | 0.8793 (1.32701) * | 0.8793 (1.13299) * |
| muon → adamw | 0.3201 (1.69713) | 0.6401 (1.39221) | 0.6401 (1.18569) |
| muon → muon | 0.8793 (1.59225) * | 0.8793 (1.29978) * | 0.8793 (1.11782) * |

Minimum selected-cell endpoint learning support (nats/token): 1.08251 / 1.39110 / 1.59934.

### wikitext103

| Pretrain → fine-tune | 60 | 240 | 720 |
|---|---:|---:|---:|
| adamw → adamw | 0.3201 (3.06888) | 0.6401 (2.95774) | 0.6401 (2.84220) |
| adamw → muon | 0.8793 (3.06633) * | 0.8793 (2.94896) * | 0.8793 (2.82733) * |
| muon → adamw | 0.1600 (3.05784) | 0.1600 (2.96487) | 0.3201 (2.86069) |
| muon → muon | 0.4397 (3.03244) | 0.4397 (2.91706) | 0.4397 (2.80012) |

Minimum selected-cell endpoint learning support (nats/token): 0.13157 / 0.22631 / 0.33057.

Three StarCoderData pairs select the upper edge at all horizons, and
WikiText AdamW→Muon does likewise. Four extension jobs (30881185–88)
cover the 2× trials at all three lengths and three FT seeds, 36 further
branches. The other pairs are bracketed. The coordinator will reanalyze
after the extension and extend again if required. Cross-sparsity matched
learning and router inference await the finalized selections.

Evidence: [initial grid analyses and next plan](../results/e4/initial_grid/),
[pretraining manifest](../results/e4/base_manifest.json).

## First LR extension, 2026-11-28 19:22 Eastern

All 36 2× branches completed and are synced to W&B, bringing the grid to
396 completed branches. The new 2× WikiText AdamW→Muon trial brackets the
1× winner for all three lengths. Every StarCoderData 960-step winner is
now interior. Three StarCoderData cells still choose the 2× Muon FT edge.

| StarCoderData cell | Mean D1 NLL at 1× | Mean D1 NLL at 2× |
|---|---:|---:|
| AdamW→Muon, 60 steps | 1.655743 | 1.593501 |
| AdamW→Muon, 240 steps | 1.327009 | 1.314648 |
| Muon→Muon, 60 steps | 1.592253 | 1.562217 |

Jobs 30887781 and 30887782 are testing 4× Muon FT on both pretraining
bases at the three horizons and three FT seeds. This adds 18 branches.

[First extension analyses and next plan](../results/e4/first_edge_round/).
