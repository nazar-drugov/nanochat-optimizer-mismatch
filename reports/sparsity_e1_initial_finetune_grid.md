# Dense-control E=1 initial fine-tuning grid

**2026-11-28, 11:22 Eastern.** Pretraining seed 42; fine-tuning seeds 1–3.
All 360 branches of the five-rate pilot completed successfully (all 360 logged
to W&B). Each of the six dataset/horizon analyses contains 60 records with
paired data seeds, best-fit evaluation packing, and pinned base checkpoints.
No divergent runs were recorded.

## Current LR choices

The grid minimizes the mean endpoint D1 NLL in nats/token. The table reports
matrix LR in units of 10^-3 and the corresponding mean D1 NLL (in parentheses).
An asterisk marks a winner at the upper tested LR edge.

### starcoderdata

| Pretrain → fine-tune | 60 | 240 | 960 |
|---|---:|---:|---:|
| adamw → adamw | 1.6869 (1.58826) * | 1.6869 (1.31887) * | 1.6869 (1.14336) * |
| adamw → muon | 1.7716 (1.54790) * | 1.7716 (1.29272) * | 1.7716 (1.11872) * |
| muon → adamw | 0.4217 (1.74067) | 0.8435 (1.40300) | 0.8435 (1.17887) |
| muon → muon | 1.7716 (1.52223) * | 1.7716 (1.27775) * | 1.7716 (1.10910) * |

Minimum selected-cell endpoint learning support (nats/token): 1.03543 / 1.37816 / 1.60425.

### wikitext103

| Pretrain → fine-tune | 60 | 240 | 720 |
|---|---:|---:|---:|
| adamw → adamw | 0.4217 (3.10007) | 0.8435 (2.99039) | 0.8435 (2.87844) |
| adamw → muon | 0.8858 (3.09965) | 0.8858 (2.98180) | 0.8858 (2.86550) |
| muon → adamw | 0.2109 (3.12378) | 0.4217 (3.02056) | 0.8435 (2.91173) |
| muon → muon | 0.8858 (3.08005) | 0.8858 (2.96513) | 0.8858 (2.85102) |

Minimum selected-cell endpoint learning support (nats/token): 0.11724 / 0.22075 / 0.32901.

All twelve WikiText cells have interior winners. For StarCoderData, three
optimizer pairs (AdamW→AdamW, AdamW→Muon, Muon→Muon) prefer the largest
tested LR at all three horizons. The already-approved edge extension adds
one 2× rate for each pair, with three FT seeds and three lengths (27 additional
branches). Jobs 30842994, 30842995 and 30842997 are queued.

## Interpretation and next milestone

E=1 has structural zero route changes. The approved LR calibration is a
necessary prerequisite for using the dense control to quantify forgetting
from optimizer mismatch. The selected rates for the three affected
StarCoderData pairs may change after extension. The cross-sparsity learning
thresholds are a separate scientific decision.

Evidence: [initial grid analyses and edge plan](../results/e1/initial_grid/),
[seed-42 pretraining bases](../results/e1/base_manifest.json).

## First LR extension, 2026-11-28 16:22 Eastern

All 27 additional branches completed and are present in W&B (387 total
E1 branches). All 240- and 960-step StarCoderData winners are now interior;
the AdamW→AdamW cell is interior at 60 steps as well. Two Muon-FT 60-step
cells still select the 2× upper boundary. The 4× trials are queued on jobs
30870527 and 30870530, adding 18 branches.

| StarCoderData 60-step pair | Earlier best D1 NLL | Best after 2× extension | LR after extension |
|---|---:|---:|---:|
| AdamW → AdamW | 1.588256 | 1.588256 | 0.001686938 |
| AdamW → Muon | 1.547899 | 1.540481 | 0.003543103 (edge) |
| Muon → Muon | 1.522234 | 1.521765 | 0.003543103 (edge) |

All 240/960-step choices remain as in the initial grid. The short 60-step
Muon→Muon improvement is just 0.000469 nats/token. Final selections await
the next extension. The scientific rule remains mean endpoint D1 NLL.

[First extension analyses and next plan](../results/e1/first_edge_round/).
