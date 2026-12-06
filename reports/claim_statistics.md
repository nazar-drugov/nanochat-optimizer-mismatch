# Significance, effect sizes and open questions behind the paper's claims

**December 6, 2026.** Setup, analysis and results for six questions raised while outlining the paper: (1) is the mismatch effect significant, (2) what are the p-values of the router correlations, (3) how large is the gap relative to total forgetting, (4) why per-step routing instability does not rise, (5) why AdamW → AdamW looks best on StarCoderData, and (6) whether the two halves of question 2 are the same question. Saved results only; no new training or forward passes.

**These tests were chosen after seeing the results and are not corrected for multiple comparisons. Treat them as exploratory.**

## Definitions

- **Unit.** Values are first averaged over the three fine-tuning seeds, leaving one value per pretrained base. There are 24 bases: 4 sparsities (E = 1, 4, 8, 16) × 2 pretraining optimizers × 3 seeds, each pretrained separately. The seeds share the same data order.
- **F**: minimum forgetting at learning of *at least* ℓ₀ (1.50 on StarCoderData, 0.25 on WikiText-103), in nats/token.
- **Gap**: mismatched minus matched, from the same base.
- Router metrics are measured on held-out D₀ at the same matched-learning points, which are mostly interpolated between run lengths.

## 1. Is the mismatch effect significant?

**Setup.** With three seeds, a sign test on one setting cannot go below p = 0.25. If mismatch did nothing, each separately pretrained base would be equally likely to show a positive or a negative gap, so the test can pool settings.

**Analysis.** Exact two-sided sign test over bases. The two datasets share bases and are never combined. The test is repeated without seed 42, which was used to select the fine-tuning learning rates.

Table: Pooled sign tests for the forgetting gap. Rows are datasets; columns give the number of bases with a positive gap and the two-sided p-value, for all bases and without seed 42.

| Dataset | Positive gaps | p | Positive without seed 42 | p |
|---|---:|---:|---:|---:|
| StarCoderData | 24/24 | 1.2 × 10⁻⁷ | 16/16 | 3.1 × 10⁻⁵ |
| WikiText-103 | 21/24 | 2.8 × 10⁻⁴ | 15/16 | 5.2 × 10⁻⁴ |

Table: Pooled sign tests for router metrics. Cells give the number of the nine sparse bases (E = 4, 8, 16 × three seeds) in which mismatch raises the metric, with the two-sided p-value.

| Metric | SC, AdamW → Muon | SC, Muon → AdamW | WT, AdamW → Muon | WT, Muon → AdamW |
|---|---:|---:|---:|---:|
| Displacement | 9/9 (0.004) | 8/9 (0.04) | 9/9 (0.004) | 8/9 (0.04) |
| MaxVio | 9/9 (0.004) | 6/9 (0.51) | 9/9 (0.004) | 2/9 (0.18) |
| Load TV | 9/9 (0.004) | 5/9 (1.0) | 9/9 (0.004) | 4/9 (1.0) |

### Dependence on the learning target

The counts above hold at the paper's targets, ℓ₀ = 1.50 and 0.25. This table repeats the forgetting test at other targets within the learning range that all runs cover, using only runs within one epoch.

Table: Number of the 24 bases with a positive forgetting gap and the exact two-sided sign-test p-value, by learning target ℓ₀ (nats/token). Bold marks the target used in the paper.

| SC ℓ₀ | Positive | p | WT ℓ₀ | Positive | p |
|---:|---:|---:|---:|---:|---:|
| 1.42 | 24/24 | 1.2 × 10⁻⁷ | 0.175 | 18/24 | 0.023 |
| **1.50** | 24/24 | 1.2 × 10⁻⁷ | 0.200 | 18/24 | 0.023 |
| 1.55 | 21/24 | 2.8 × 10⁻⁴ | 0.225 | 18/24 | 0.023 |
| 1.60 | 17/24 | 0.064 | **0.250** | 21/24 | 2.8 × 10⁻⁴ |
| 1.65 | 18/24 | 0.023 | 0.275 | 23/24 | 3.0 × 10⁻⁶ |
| 1.70 | 15/24 | 0.31 | 0.300 | 23/24 | 3.0 × 10⁻⁶ |
| | | | 0.320 | 24/24 | 1.2 × 10⁻⁷ |

![Mismatch gap against the learning target for every sparsity and pretraining optimizer, mean ± SD over three bases](paper-figures/appendix_gap_by_target.png)

On StarCoderData the effect weakens at high targets: the mean gap turns negative for AdamW-pretrained E = 4 (above about 1.56) and E = 1 (above about 1.61), and for Muon-pretrained E = 16 (above about 1.67). On WikiText-103 it strengthens with the target; the exceptions at low targets are Muon-pretrained E = 1 and E = 4. At E = 8 the gap is positive over the whole range in both datasets and for both pretraining optimizers. The p-values at different targets use the same models and are not independent tests.

**Reading.** At the paper's targets, mismatch generally raises forgetting and displacement across the settings studied. Load imbalance rises reliably only for AdamW → Muon. The tests concern direction, not size, and say nothing about any single E.

## 2. What are the p-values of the router correlations?

**Setup.** Within each pretraining seed, ρ(m, F) is the Spearman correlation between a router metric and forgetting across 12 sparse settings (E × pretraining × fine-tuning optimizer). ρ(Δm, ΔF) correlates the *gaps* in both across 6 optimizer switches (E × pretraining optimizer). The reported ρ is the mean over the three seeds.

**Analysis.** Permutation test: shuffle which setting each forgetting value belongs to, using the same shuffle for all three seeds, and recompute the mean ρ. The two-sided p-value is the share of shuffles with a correlation at least as strong. 20,000 random shuffles for 12 settings; all 720 for 6.

Table: Seed-averaged Spearman correlations with permutation p-values in parentheses. Rows are router metrics; columns separate datasets and the two correlations.

| Metric | SC ρ(m, F) | SC ρ(Δm, ΔF) | WT ρ(m, F) | WT ρ(Δm, ΔF) |
|---|---:|---:|---:|---:|
| Displacement | 0.54 (0.05) | 0.83 (0.02) | 0.38 (0.18) | 0.66 (0.15) |
| MaxVio | 0.21 (0.47) | 0.14 (0.72) | 0.22 (0.45) | 0.37 (0.45) |
| Load TV | 0.27 (0.34) | 0.18 (0.69) | 0.32 (0.26) | 0.33 (0.52) |

**Reading.** Only displacement on StarCoderData falls near or below 0.05, and no entry would survive a Bonferroni correction for these 12 tests. The association is suggestive, not established. With six points, a large p-value is also not evidence of no association. ρ(m, F) mixes sparsities, and the metrics themselves rise with E.

## 3. How large is the gap relative to total forgetting?

**Setup.** The same absolute gap means more on WikiText-103, where forgetting is about a third as large as on StarCoderData.

**Analysis.** Mean gap divided by mean *matched* forgetting, so +25% means 25% more forgetting from switching optimizer.

Table: Mismatch gap as a percentage of matched forgetting. Cells give the ratio of means over three bases, with the range of the individual bases in brackets.

| Dataset, pretraining | E = 1 | E = 4 | E = 8 | E = 16 |
|---|---:|---:|---:|---:|
| SC, AdamW | +18% [+8, +35] | +21% [+19, +23] | +25% [+18, +33] | +30% [+19, +44] |
| SC, Muon | +12% [+7, +15] | +43% [+38, +47] | +38% [+35, +41] | +15% [+12, +17] |
| WT, AdamW | +16% [+12, +19] | +19% [+17, +21] | +10% [+9, +11] | +27% [+22, +32] |
| WT, Muon | +2% [−2, +4] | −5% [−14, +2] | +27% [+25, +28] | +16% [+14, +17] |

**Reading.** In relative terms the WikiText-103 penalty is often as large as the StarCoderData one. There is no consistent trend with sparsity. The percentages depend on ℓ₀.

## 4. Why does per-step instability not rise?

**Setup.** At matched learning, mismatch raises the mean fraction of routes that change per checkpoint interval in 36 of 36 sparse comparisons, but the same quantity per optimizer step in only 22 of 36.

**Analysis.** Look up which run lengths the two sides of a comparison come from.

Table: Example, StarCoderData, E = 8, AdamW-pretrained. Rows are the two fine-tuning optimizers; columns give the run lengths behind the matched-learning point in all nine runs and the mean observed route changes per 100 steps.

| Fine-tuning | Run lengths used | Changes per 100 steps |
|---|---|---:|
| AdamW (matched) | between 60 and 240 steps | 0.66 |
| Muon (mismatched) | 960 steps | 0.21 |

**Reading.** Longer runs have wider checkpoint gaps and therefore a lower observed per-step rate, so this comparison largely reflects run length rather than mismatch. At equal run length the checkpoints are identical, and both versions rise in the same 159 of 180 comparisons. Between-checkpoint instability is left out of the paper's correlation table for this reason. See [the interval table](replicated_router_mechanism_evidence.md#how-long-is-each-adjacent-instability-interval).

## 5. Why does AdamW → AdamW look best on StarCoderData?

**Setup.** F and learning are measured relative to each base's *own* starting loss. Muon-pretrained bases start lower on D₀ and on both fine-tuning sets, so AdamW → AdamW could look good only because its starting point is worse.

**Analysis.** Repeat the comparison in absolute losses: the lowest D₀ loss each pair reaches at a given D₁ loss or better, interpolated between run lengths as for F. Five targets per sparsity, evenly spaced over the D₁-loss range that every run covers, so 20 comparisons per dataset.

Table: Optimizer pair with the lowest absolute D₀ loss, counted over 20 sparsity × target comparisons. "One epoch" limits WikiText-103 to runs of at most 720 steps, as in the paper's trade-off figure; StarCoderData never exceeds one epoch.

| Best pair | StarCoderData | WikiText-103, one epoch | WikiText-103, all lengths |
|---|---:|---:|---:|
| AdamW → AdamW | 13 | 0 | 0 |
| Muon → Muon | 4 | 16 | 18 |
| AdamW → Muon | 2 | 0 | 0 |
| Muon → AdamW | 1 | 4 | 2 |

**Reading.** On StarCoderData, AdamW → AdamW is still usually best, so the starting point does not explain it. The cause is unknown. On WikiText-103, Muon → Muon usually gives the best final model, which F alone does not show. The mismatch gap is unaffected, because both of its sides start from the same base.

## 6. Are the two halves of question 2 the same question?

No. They use the same runs but test different links.

Table: The three comparisons behind question 2. Columns give what is compared and where the evidence is.

| Question | Compares | Evidence |
|---|---|---|
| Does mismatch change routing? | Metric, mismatched vs matched | [Router effects figure](paper-figures/q2_router_effects.png); section 1 above |
| Does routing go with forgetting? | Metric vs F, across settings | ρ(m, F), section 2 |
| Do the two effects move together? | Change in metric vs change in F | ρ(Δm, ΔF), section 2 |

The first can hold without the second: MaxVio rises in every AdamW → Muon comparison but correlates only weakly with forgetting. None of the three is causal evidence. At E = 1 the StarCoderData gap exists with no routing at all.

## Limitations

- Three bases per setting, so significance comes only from pooling settings. Pooled tests do not support claims about one E.
- The sign test treats the bases as independent. They share training data and, within each setting, the selected learning rate.
- The permutation tests treat settings as exchangeable, although they share sparsities and optimizers.
- All matched-learning results depend on ℓ₀. Section 1 shows this for the forgetting gap; the router results and percentage gaps are reported at the paper's targets only.

## Supporting data

Generated by `python -m scripts.claim_statistics` ([source](../scripts/claim_statistics.py), [tests](../tests/test_claim_statistics.py)):

- [Sign tests](../results/claim_statistics/sign_tests.csv), [dependence on ℓ₀](../results/claim_statistics/target_sensitivity.csv) and [by setting](../results/claim_statistics/target_sensitivity_by_setting.csv) (section 1)
- [Correlation tests](../results/claim_statistics/correlation_tests.csv) (section 2)
- [Percentage gaps](../results/claim_statistics/percentage_gaps.csv) (section 3)
- [Absolute-loss comparison](../results/claim_statistics/absolute_frontier.csv) (section 5)

Section 4 uses the existing [matched-learning run values](../results/router_mechanism/replicated/horizon-diagnostics/run_matched_learning_metrics.csv) and [consolidated report](replicated_router_mechanism_evidence.md).
