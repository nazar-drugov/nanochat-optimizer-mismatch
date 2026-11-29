# Cross-sparsity optimizer mismatch, matched learning, and router mechanisms

**2026-11-29 · Retrospective analysis of the completed pilot grids.** This
report answers the three questions in [the experiment specification](../docs/report.tex)
using the saved seed-42 pilot data. It introduces no new training runs. The
conclusions at the proposed thresholds are exploratory, conditional on the
particular pretrained checkpoints and selected-LR pilots.

## Executive findings

- **Mismatch is dataset- and direction-dependent.** At the common endpoint
  targets, switching optimizers increases forgetting in every StarCoderData
  cell. For WikiText-103, all AdamW-pretrained switches increase forgetting,
  while Muon-pretrained switches *reduce* forgetting at E=1 and E=4 and
  increase it at E=8 and E=16.
- **There is no consistent increase of the mismatch penalty with sparsity.**
  Muon→Muon forgetting is markedly lower in sparse models than in the dense
  control, particularly on WikiText. AdamW→Muon forgetting is nearly flat
  across E. Some trends disappear when the dense control is omitted.
- **Router instability is associated with some mismatch differences.** At
  fixed learning, pooled correlations with MaxVio and load balance are weak.
  Route replay reduces a small fraction of forgetting and much of the
  difference between optimizers persists with base routing.
- **Suggested primary thresholds:** 1.50 nats/token on StarCoderData and
  0.25 on WikiText-103 (the previous E8 choices). Both are interior to the
  common three-horizon support of every seed and optimizer pair. The
  sensitivity curves below document how the findings change with the threshold.

## 1. Cohort, controls and estimand

The common design uses E=1, 4, 8, 16, both pretrained optimizers on seed 42,
both FT optimizers, and matched FT seeds 1, 2, 3. The selected LR for each
architecture × dataset × optimizer pair × horizon minimizes mean final D1
negative log-likelihood across FT seeds. Only the original horizons shared
by every architecture enter this comparison (StarCoderData 60/240/960;
WikiText 60/240/720 steps). E8's other base seeds and long extensions remain
valid separately in [the main E8 analysis](matched_learning_analysis.md).

We use token-weighted NLL in nats/token on fixed held-out D0 and D1 sets.
Learning is the reduction from that model's own base D1 loss; forgetting is
the increase from its own base D0 loss. Identical improvement need not imply
identical absolute D1 loss across different bases. Pretraining uses the
same data order and 3B-token budget with ~118M active parameters; the total
parameter counts are 117.6M, 228.3M, 375.7M and 670.7M. The dense E1 control
has routing losses disabled and a structural identity route. Base validation
loss and selected pretraining LRs differ with E (see [pretraining report](sparsity_pretraining_complete.md)).
Thus these comparisons address changing expert count and capacity at fixed
active parameters, with independently tuned optimizer settings.

For each FT seed separately, join the three separately decayed endpoint
measurements in horizon order in the (L,F) plane. Apply the paper's definition
\(F(\ell_0)=\min_{L\geq\ell_0} F\): find the minimum over admissible measured
vertices and interpolated crossings with the threshold, including descending
segments. There is no extrapolation or added origin. A selected vertex may
learn more than the threshold. Average the three seed minima; error bars are
sample SD across FT seeds conditional on base 42. This differs from taking the
minimum of a seed-average curve and also from the earlier *within-run*
estimand. Intermediate checkpoints are used for the supplementary stability
trajectories, which have different LR schedules from independently decayed endpoints.

![Endpoint curves by expert count and dataset](../results/cross_sparsity/endpoint_curves.png)

Each curve contains three independently tuned endpoints. Circles/squares/diamonds
represent the short/middle/long horizons; error bars show means ± 1 sample SD
in both axes. Dotted lines mark the proposed targets. The seed-level
endpoints (including raw D0/D1 NLL and individual learning rates) and all
selected-run saved checkpoints are available in the
[endpoint table](../results/cross_sparsity/selected_endpoints.csv) and
[trajectory table](../results/cross_sparsity/selected_trajectories.csv).

## 2. Endpoint learning thresholds

A threshold is interior to a group's endpoint support if it falls between
its minimum and maximum learning. For comparability require the intersection
of the supports of **every** optimizer pair, expert count, and FT seed,
not just overlap of mean curves. The support depends only on learning.

| Expert count | StarCoderData learning support | WikiText-103 learning support |
|---:|---:|---:|
| 1 | [1.3234, 1.6042] | [0.1699, 0.3290] |
| 4 | [1.2542, 1.5993] | [0.1697, 0.3306] |
| 8 | [1.2743, 1.6407] | [0.1646, 0.3361] |
| 16 | [1.3126, 1.6620] | [0.1642, 0.3386] |
| **All E intersection** | **[1.3234, 1.5993]** | **[0.1699, 0.3290]** |
| **Suggested ℓ₀** | **1.50** | **0.25** |

The existing E8 targets are well within the shared range. The proposed
cross-E choices carry them forward based on learning support and the earlier
agreement, rather than optimizing the threshold for a particular F effect.
They were previously agreed for E8 and are exploratory for cross-E inference. They are also high enough to require
meaningful learning, and neither requires extrapolation. The exact interval,
including within-run support for future analyses, is in [common_support.csv](../results/cross_sparsity/common_support.csv).
The analysis below scans 301 evenly spaced points in the common endpoint
interval plus the primary and reference targets. This is a sensitivity
analysis, so we retain reversals and local minima of F wherever they occur.

## 3. Question 1 — how forgetting scales with optimizer pair and sparsity

### Headline minimum forgetting F(ℓ₀)

Entries are mean ± sample SD, nats/token; bold denotes the lower of the two
FT options for each pretrained optimizer within a row. (A = AdamW, M = Muon.)

**StarCoderData (ℓ₀ = 1.50)**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | **0.6890 ± 0.0120** | 0.7915 ± 0.0119 | 0.9246 ± 0.0104 | **0.8614 ± 0.0048** |
| 4 | **0.6433 ± 0.0041** | 0.7885 ± 0.0065 | 0.9986 ± 0.0147 | **0.6788 ± 0.0060** |
| 8 | **0.6564 ± 0.0064** | 0.7722 ± 0.0051 | 0.9132 ± 0.0065 | **0.6499 ± 0.0041** |
| 16 | **0.5666 ± 0.0141** | 0.8155 ± 0.0124 | 0.7545 ± 0.0213 | **0.6720 ± 0.0070** |

**WikiText-103 (ℓ₀ = 0.25)**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | **0.2154 ± 0.0003** | 0.2517 ± 0.0029 | **0.2578 ± 0.0024** | 0.2623 ± 0.0013 |
| 4 | **0.1966 ± 0.0018** | 0.2302 ± 0.0020 | **0.2009 ± 0.0009** | 0.2340 ± 0.0038 |
| 8 | **0.2018 ± 0.0016** | 0.2240 ± 0.0015 | 0.2415 ± 0.0022 | **0.1884 ± 0.0012** |
| 16 | **0.1983 ± 0.0050** | 0.2516 ± 0.0050 | 0.2108 ± 0.0003 | **0.1842 ± 0.0004** |

![Minimum forgetting versus E](../results/cross_sparsity/forgetting_by_sparsity.png)

### Paired optimizer-switch contrasts

Each contrast is switched − matched F, paired within pretrained base and FT seed.
Positive means more forgetting when switching.

| E | SC AdamW base | SC Muon base | WT AdamW base | WT Muon base |
|---:|---:|---:|---:|---:|
| 1 | +0.1025 ± 0.0092 | +0.0632 ± 0.0105 | +0.0363 ± 0.0027 | -0.0045 ± 0.0032 |
| 4 | +0.1452 ± 0.0045 | +0.3198 ± 0.0203 | +0.0336 ± 0.0017 | -0.0332 ± 0.0029 |
| 8 | +0.1158 ± 0.0026 | +0.2634 ± 0.0024 | +0.0222 ± 0.0008 | +0.0531 ± 0.0012 |
| 16 | +0.2489 ± 0.0064 | +0.0825 ± 0.0231 | +0.0533 ± 0.0027 | +0.0266 ± 0.0004 |

All three seed-paired contrasts agree in sign in each of the 16 primary
cells. Nonetheless, the experiment has only three FT seeds per cell tuned
on the same seeds and one pretrained seed per E. The specification calls
for five FT seeds and permutation inference. With three pairs, even an
exact one-sided paired sign-randomization test cannot give p < 0.125. We
therefore report effect sizes and seed spread rather than claiming
population-level significance from this pilot. E8's separate three-base
study has stronger replication. The negative WT Muon-base results at
E=1/4 are substantive descriptive counterexamples at this threshold.

### Logarithmic trend with E

Descriptive OLS fits of F = a + b log₂(E) across the four architecture means;
b is the change in nats/token per doubling of E. The four-point fit includes
the dense control, and the three-point MoE-only fit tests its influence.

| Dataset | Setting | Slope all E | R² all E | Slope E≥4 | R² E≥4 |
|---|---|---:|---:|---:|---:|
| SC | adamw → adamw | -0.0259 | 0.731 | -0.0383 | 0.624 |
| SC | adamw → muon | +0.0032 | 0.096 | +0.0135 | 0.381 |
| SC | muon → adamw | -0.0371 | 0.381 | -0.1220 | 0.971 |
| SC | muon → muon | -0.0508 | 0.783 | -0.0034 | 0.050 |
| WT | adamw → adamw | -0.0041 | 0.657 | +0.0009 | 0.101 |
| WT | adamw → muon | -0.0018 | 0.045 | +0.0107 | 0.547 |
| WT | muon → adamw | -0.0092 | 0.351 | +0.0049 | 0.054 |
| WT | muon → muon | -0.0212 | 0.924 | -0.0249 | 0.812 |

Muon→Muon benefits substantially from moving from dense to sparse in both
datasets. On StarCoderData that trend nearly vanishes within sparse models.
For AdamW→Muon, the full-E slopes are close to zero. Muon→AdamW on
StarCoderData peaks at E=4, then decreases at E=8 and E=16. The corresponding
WikiText curve is nonmonotone. No optimizer direction shows a consistent
monotonic mismatch penalty across E. The slopes are descriptive of three
or four architecture means; they cannot establish a general scaling law.

### Does the threshold drive the conclusion?

![Mismatch penalty over the full common endpoint support](../results/cross_sparsity/threshold_sensitivity.png)

The full sensitivity grid is available in [threshold_sensitivity.csv](../results/cross_sparsity/threshold_sensitivity.csv).
Some important contrasts change direction. On StarCoderData the AdamW-base
mismatch effect is negative at high thresholds for E=1/4, while E=8/16
remain positive over the sampled support. Muon-base StarCoderData E=4
remains positive across the interval, but E=1/8/16 have regions of reversal.
On WikiText all four AdamW-base penalties remain positive; Muon-base E=8/16
also remain positive. E1 Muon-base switches reverse sign around ℓ₀=0.254,
and E4 around 0.304. These counterexamples matter, and the primary thresholds
should be interpreted together with the sensitivity curve.

| Dataset, learning threshold | E=1 AdamW / Muon base | E=4 AdamW / Muon base | E=8 AdamW / Muon base | E=16 AdamW / Muon base |
|---|---:|---:|---:|---:|
| SC 1.40 | +0.2229 / +0.0075 | +0.1255 / +0.1973 | +0.2521 / +0.0934 | +0.1755 / +0.0013 |
| SC 1.50 | +0.1025 / +0.0632 | +0.1452 / +0.3198 | +0.1158 / +0.2634 | +0.2489 / +0.0825 |
| SC 1.55 | +0.0256 / -0.0115 | +0.0341 / +0.2785 | +0.0870 / +0.2669 | +0.2298 / +0.1239 |
| WT 0.20 | +0.0594 / -0.0375 | +0.0438 / -0.0272 | +0.0365 / +0.0374 | +0.0583 / +0.0169 |
| WT 0.25 | +0.0363 / -0.0045 | +0.0336 / -0.0332 | +0.0222 / +0.0531 | +0.0533 / +0.0266 |
| WT 0.30 | +0.0217 / +0.0524 | +0.0299 / -0.0032 | +0.0158 / +0.0551 | +0.0536 / +0.0270 |

### Estimand robustness: exact equality and observed endpoints

The paper's minimum-learning definition allows a higher-learning vertex
when it has lower F. StarCoderData E8 AdamW→Muon selects such a vertex in
all three seed curves (mean achieved L=1.7240); its exact-equality F is
0.8391 versus the primary minimum 0.7722. Under strict L=ℓ₀ interpolation
all primary mismatch signs are preserved. All WikiText selections attain
exactly the target, so equality and minimum-learning estimates coincide.

An additional conservative discretization keeps only actual eligible
endpoints. On WT the Muon-base E1/E4 contrasts change from −0.0045/−0.0332
to +0.1299/+0.0634. However, the switched arms then reach mean L=0.3296/0.3313
(at 720 steps), whereas matched arms reach 0.2762/0.2749 (240 steps).
This is a comparison at substantially unequal learning. The reversal shows
that the interpolation matters, and denser sampled endpoint horizons would
improve our ability to measure the curve itself. The original three-length
pilot cannot settle these differences without assumptions about the curve
between observed endpoints. For all remaining primary cells signs agree
under both alternative estimands. See [estimator checks](../results/cross_sparsity/estimator_checks.csv).

## 4. Question 2 — router stability and expert balance

Matched-learning endpoints use the same winning LRs, bracketing horizons and interpolation weights as the forgetting analysis. For each saved endpoint, the hard load distribution is the empirical distribution over the exact scored evaluation-token positions. For each optimizer-pair × architecture cell, we average the per-layer diagnostic over ten layers and three FT seeds; when presenting a layer separately I average only across seeds. The resulting Spearman coefficient measures rank association between design-cell means. Each dataset is analyzed separately; the sparse hard-statistic cohort comprises 12 cells (E=4, 8, 16 × four optimizer pairs). E=1 has structural zero hard flips, imbalance, marginal TV and replay effect; it is excluded from router correlations to avoid a structural confound. None of the new sparsities has multiple pretraining seeds. The coefficients are descriptive, with no treatment-level statistical significance established. Raw layer diagnostics are measured at actual endpoints; a threshold crossing is an interpolation of neighboring scalar diagnostic measurements, not a measurement of an actual checkpoint.

**The principal spec metrics are weakly related to cross-sparsity forgetting.** In StarCoderData the chance-normalized flip rate (φ / [1−Σᵢp₀ᵢp₁ᵢ]) has more association with F than the unnormalized rate; on WikiText all three primary metrics are weak. Within each E, D0 raw-flip versus F Spearman is +0.80, +0.80, +0.80 for E4/E8/E16 in StarCoderData and −0.40, +0.80, +0.40 in WikiText (only four cells per E). D0 MaxVio and marginal load TV provide little evidence of a monotonic across-sparsity forgetting relation.

| Metric | SC D0 | SC D1 | WT D0 | WT D1 |
|---|---:|---:|---:|---:|
| Instability (flip rate) | +0.38 | +0.17 | +0.11 | +0.12 |
| MaxVio | +0.08 | -0.35 | +0.03 | -0.13 |
| Hard load TV to base | +0.13 | -0.06 | +0.10 | +0.22 |
| Churn (flip rate − load TV) | +0.50 | +0.45 | +0.12 | +0.12 |
| Chance-normalized instability | +0.73 | +0.53 | +0.24 | +0.20 |
| Hard load CV | +0.03 | -0.33 | +0.07 | -0.08 |
| Normalized hard load entropy | -0.39 | +0.47 | -0.28 | +0.06 |
| Hard load Gini | +0.04 | -0.28 | +0.07 | -0.10 |
| Hard load TV to uniform | +0.04 | -0.37 | +0.07 | -0.10 |
| MaxVio change vs base | +0.08 | +0.08 | +0.06 | +0.10 |
| D0–D1 hard load overlap | +0.02 | +0.02 | +0.07 | +0.07 |
| Base D0–D1 load overlap | +0.14 | +0.14 | +0.04 | +0.04 |
| Mean relative expert weight change | +0.17 | — | +0.20 | — |
| Relative expert weight change CV | -0.10 | — | +0.11 | — |
| Cumulative training load CV | -0.36 | — | -0.15 | — |
| Training load TV to base D0 | -0.34 | — | -0.17 | — |
| Training load TV to base D1 | +0.01 | — | +0.21 | — |
| Input-driven flip fraction* | -0.04 | — | -0.01 | — |
| Router-weight-driven flip fraction* | -0.07 | — | +0.01 | — |
| Either-driven flip fraction* | -0.04 | — | +0.12 | — |
| Interaction-only flip fraction* | +0.25 | — | +0.03 | — |

*Flip-cause fractions use all-position historical attribution counts to retain comparability at E8. The primary hard flip and load measures use scored positions only. Rich E4/E16 also contain separately scored-only attribution. Cumulative training loads and expert changes are model-level training diagnostics associated with the D0 record, so D1 is omitted. Dashes indicate metrics unavailable for that distribution/cohort or undefined. Churn measures route changes in excess of what is required by marginal load drift; normalized entropy divides entropy by log(E). D0–D1 load overlap is the sum of minima of the two marginal loads for each layer. Historical E8 has exact D1 scored-token summary statistics but no D1 endpoint hard IDs, so the D1 E8 summaries cannot be independently recomputed token-by-token.*

![StarCoderData forgetting versus mean D0 hard routing diagnostics](../results/cross_sparsity/router_scatter_starcoderdata.png)

![WikiText forgetting versus mean D0 hard routing diagnostics](../results/cross_sparsity/router_scatter_wikitext103.png)

### Per-layer correlations required by the spec

Each row lists Spearman across the same 12 cells for one layer (zero-indexed). The across-layer correlations above are computed after taking a mean across layers and are not an average of these coefficients.

| Dataset / D0 statistic | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SC Instability (flip rate) | +0.44 | +0.29 | +0.43 | +0.48 | +0.30 | +0.27 | -0.06 | +0.03 | +0.13 | +0.01 |
| SC MaxVio | -0.04 | +0.25 | +0.10 | +0.15 | +0.04 | -0.06 | -0.08 | -0.16 | -0.07 | -0.11 |
| SC Hard load TV to base | -0.01 | +0.28 | +0.27 | +0.12 | +0.20 | +0.13 | -0.06 | -0.13 | +0.11 | +0.10 |
| WT Instability (flip rate) | +0.01 | +0.13 | +0.42 | +0.35 | +0.22 | +0.27 | +0.14 | +0.22 | +0.25 | +0.13 |
| WT MaxVio | +0.01 | -0.08 | -0.06 | +0.18 | +0.08 | +0.08 | +0.17 | +0.13 | +0.10 | +0.09 |
| WT Hard load TV to base | +0.06 | -0.17 | +0.13 | +0.20 | +0.22 | +0.17 | +0.18 | +0.20 | +0.19 | +0.16 |

Per-layer scatter plots: [SC instability](../results/cross_sparsity/router_layers_flip_rate_starcoderdata.png), [SC MaxVio](../results/cross_sparsity/router_layers_maxvio_starcoderdata.png), [WT instability](../results/cross_sparsity/router_layers_flip_rate_wikitext103.png), [WT MaxVio](../results/cross_sparsity/router_layers_maxvio_wikitext103.png). The observed longest-common-horizon checkpoint trajectories, with mean and FT-seed SD, are available for [SC](../results/cross_sparsity/router_timecourse_starcoderdata.png) and [WT](../results/cross_sparsity/router_timecourse_wikitext103.png). These time courses use actual decay-run checkpoints and selected LR, not virtual points.

### Rich probability-level diagnostics (E4 and E16 only)

The historical E8 checkpoint summaries do not include rich probability diagnostics. These correlations therefore use eight cells (E4/E16) independently by dataset, and must not be compared as if the sample were identical to the primary table. JS and TV here compare the base/current soft probability vector token-by-token before averaging; they differ from the hard marginal TV across experts in the first table. The soft entropy change has positive rank association with F, but paired soft distribution drift is essentially uncorrelated with F on these data.

| Metric | SC D0 | SC D1 | WT D0 | WT D1 |
|---|---:|---:|---:|---:|
| Mean softmax entropy / log(E) | +0.33 | +0.29 | +0.26 | +0.40 |
| Entropy change / log(E) | +0.45 | -0.14 | +0.62 | +0.29 |
| Top-2 probability margin | -0.21 | +0.14 | -0.12 | -0.07 |
| Selected gate | -0.10 | +0.10 | -0.12 | -0.07 |
| Gate relative to uniform (E × gate) | -0.48 | -0.29 | -0.31 | -0.26 |
| Mean paired soft JS drift (nats) | +0.10 | -0.10 | +0.02 | +0.02 |
| Mean paired soft TV drift | +0.10 | -0.05 | +0.02 | +0.02 |
| Soft mean expert-load CV | -0.10 | -0.38 | -0.05 | -0.17 |
| Soft mean expert-load MaxVio | +0.05 | -0.33 | -0.05 | -0.26 |
| Soft load entropy / log(E) | -0.05 | +0.40 | +0.05 | +0.26 |
| Hard vs soft marginal load TV | +0.24 | -0.52 | -0.12 | -0.05 |
| Raw z-loss | +0.05 | -0.29 | -0.05 | -0.14 |

### Does switching optimizers increase instability?

Define Δ as switched minus matched at the same pretraining optimizer and learning target, with seed-wise pairing before averaging. Instability increases for five of six sparse comparisons in each dataset. E16 Muon→AdamW is the exception on both tasks; the flip-rate decrease coexists with higher forgetting. For WikiText E4 Muon→AdamW, instability increases even though mismatch improves forgetting. These are scientifically important counterexamples to a universal monotonic relationship. MaxVio also decreases for E16 Muon-base switches on both datasets and for E8 Muon-base WikiText. Across the six paired design contrasts, Spearman of ΔF with Δflip is +0.77 (SC) and +0.71 (WT), with ΔMaxVio +0.09 and +0.14, and with Δhard-TV +0.14 and +0.26. Pairing removes some baseline differences but these six cells are still a small descriptive comparison.

| Dataset | E | Base optimizer | ΔF | Δflip | ΔMaxVio | Δhard TV | ΔF_route |
|---|---:|---|---:|---:|---:|---:|---:|
| SC | 4 | adamw | +0.1452 | +0.0288 | +0.1156 | +0.0320 | +0.0084 |
| SC | 4 | muon | +0.3198 | +0.1014 | +0.0246 | +0.0100 | +0.0763 |
| SC | 8 | adamw | +0.1158 | +0.0360 | +0.1229 | +0.0318 | +0.0036 |
| SC | 8 | muon | +0.2634 | +0.0639 | +0.0193 | +0.0037 | +0.0585 |
| SC | 16 | adamw | +0.2489 | +0.1175 | +0.4724 | +0.0825 | +0.0323 |
| SC | 16 | muon | +0.0825 | -0.0046 | -0.0728 | -0.0149 | +0.0142 |
| WT | 4 | adamw | +0.0336 | +0.0159 | +0.0350 | +0.0105 | +0.0009 |
| WT | 4 | muon | -0.0332 | +0.0060 | +0.0049 | +0.0006 | +0.0062 |
| WT | 8 | adamw | +0.0222 | +0.0291 | +0.0664 | +0.0130 | -0.0014 |
| WT | 8 | muon | +0.0531 | +0.0383 | -0.0071 | -0.0003 | +0.0140 |
| WT | 16 | adamw | +0.0533 | +0.0786 | +0.1645 | +0.0191 | +0.0051 |
| WT | 16 | muon | +0.0266 | -0.0022 | -0.0020 | +0.0008 | +0.0061 |

### Sensitivity using actual eligible endpoints only

For each seed, selecting the observed endpoint with least F subject to L ≥ ℓ₀ avoids virtual states but has unequal achieved learning. Across the 12 sparse design cell means L ranges 1.510–1.757 on SC and 0.271–0.339 on WT, making this a sanity check rather than an equal-learning estimate. All actual-endpoint F/L cell means were independently cross-checked against the endpoint estimator's measured-only table.

| D0 metric | SC design-cell ρ (n=12) | WT design-cell ρ (n=12) | SC mismatch Δ ρ (n=6) | WT mismatch Δ ρ (n=6) |
|---|---:|---:|---:|---:|
| Instability | +0.40 | +0.29 | +0.31 | +0.20 |
| MaxVio | −0.08 | −0.13 | +0.03 | −0.71 |
| Hard TV | −0.06 | −0.06 | −0.14 | −0.71 |
| Churn | +0.55 | +0.32 | +0.37 | +0.77 |
| Chance-normalized instability | +0.59 | +0.61 | +0.31 | +0.26 |
| Achieved L | +0.59 | +0.85 | +0.14 | +0.71 |

The actual-endpoint associations differ from the primary results, particularly for mismatched WikiText imbalance/load TV and for the positive paired ΔF-vs-Δflip relationship. All six sparse contrasts in both datasets have positive raw flip-rate differences in this sensitivity, but uneven learning confounds the comparison. D0 balance remains poorly associated with forgetting in the design-cell correlations. The result is evidence against a simple universal mechanism, and for reporting estimator sensitivity explicitly. [Measured cell values](../results/cross_sparsity/router_actual_sensitivity_cells.csv), [paired contrasts](../results/cross_sparsity/router_actual_sensitivity_mismatch_cells.csv), [all sensitivity coefficients](../results/cross_sparsity/router_actual_sensitivity_correlations.csv).

### Router audit tables

Full audit tables: [source endpoint layers](../results/cross_sparsity/router_endpoint_layers.csv), [matched layer rows](../results/cross_sparsity/router_matched_layers.csv), [matched seed means](../results/cross_sparsity/router_matched_seeds.csv), [matched cell means and seed SDs](../results/cross_sparsity/router_matched_cells.csv), [all layer/cell/conditional-seed correlations](../results/cross_sparsity/router_correlations.csv), [paired cell contrasts](../results/cross_sparsity/router_mismatch_cells.csv), [paired contrast correlations](../results/cross_sparsity/router_mismatch_correlations.csv), and [observed time courses](../results/cross_sparsity/router_timecourse.csv).


## 5. Question 3 — causal route replay

At an actual fine-tuned checkpoint, replay forces the base model's expert
IDs on the identical D0 input prefixes. The current model's router still
supplies the softmax probability of the forced expert, and all fine-tuned
weights remain in use. Define

\[
 F_{\mathrm{route}}=\mathcal L(\theta_1,r_1)-\mathcal L(\theta_1,r_0),\qquad
 F_{\mathrm{fixed}}=\mathcal L(\theta_1,r_0)-\mathcal L(\theta_0,r_0).
\]

The implemented intervention therefore identifies the effect of forcing the
hard expert assignments conditional on a particular fine-tuned model,
including downstream hidden-state effects. Soft gating, shared weight
changes, and interactions between weights and expert assignments may remain
in the fixed-route term. At the proposed threshold, interpolate the two
signed replay terms using exactly the same weights as the primary F. All
seed-level sums F_route + F_fixed reproduce F. Six of 72 sparse selections
are actual endpoints; the remainder are interpolants of measured replay
reductions. They cannot be executed as a model at the interpolated position.
The causal measurement is at the contributing actual endpoints.

### Signed routing component and share of total forgetting

Each entry gives mean F_route in nats/token, with F_route / F in parentheses
(the ratio of cell means, expressed as a percent). F_fixed is F − F_route
and is available in the [cell-level replay data](../results/cross_sparsity/router_matched_cells.csv).

**StarCoderData**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0000 (0.0%) |
| 4 | 0.0384 (6.0%) | 0.0468 (5.9%) | 0.1194 (12.0%) | 0.0432 (6.4%) |
| 8 | 0.0399 (6.1%) | 0.0436 (5.6%) | 0.1026 (11.2%) | 0.0441 (6.8%) |
| 16 | 0.0383 (6.8%) | 0.0706 (8.7%) | 0.0757 (10.0%) | 0.0614 (9.1%) |

**WikiText-103**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0000 (0.0%) | 0.0000 (0.0%) |
| 4 | 0.0083 (4.2%) | 0.0091 (4.0%) | 0.0126 (6.3%) | 0.0063 (2.7%) |
| 8 | 0.0130 (6.4%) | 0.0116 (5.2%) | 0.0221 (9.2%) | 0.0081 (4.3%) |
| 16 | 0.0123 (6.2%) | 0.0174 (6.9%) | 0.0147 (7.0%) | 0.0086 (4.7%) |

The signed replay share is 5.6–12.0% on StarCoderData and 2.7–9.2% on WikiText
for sparse cells. All 72 sparse seed-level matched-learning estimates
have positive signed replay reductions, while the E1 identity control is
exactly zero. Replay thus provides evidence for a real but quantitatively
limited hard-route contribution. Most of the learning–forgetting trade-off
persists under base route choices. The reverse-order decomposition, also
saved, generally yields different magnitudes, reflecting interactions with
model weights. We do not interpret the share as a unique additive mediation
fraction independent of the intervention order.

### Does routing account for the optimizer mismatch effect?

For each pretrained optimizer, compare the signed replay term of the
switched and matched FT arms. ΔF_route is only one term in the difference
ΔF = ΔF_route + ΔF_fixed. The table gives ΔF_route and its 95% conditional
paired document-bootstrap interval. Dense-control deltas are exactly zero.

| E | SC AdamW base | SC Muon base | WT AdamW base | WT Muon base |
|---:|---:|---:|---:|---:|
| 4 | +0.00838 [+0.00765, +0.00910] | +0.07626 [+0.07485, +0.07771] | +0.00086 [+0.00063, +0.00108] | +0.00625 [+0.00593, +0.00656] |
| 8 | +0.00364 [+0.00237, +0.00482] | +0.05852 [+0.05730, +0.05979] | -0.00135 [-0.00171, -0.00099] | +0.01399 [+0.01350, +0.01453] |
| 16 | +0.03234 [+0.03147, +0.03321] | +0.01422 [+0.01349, +0.01496] | +0.00515 [+0.00481, +0.00550] | +0.00610 [+0.00567, +0.00656] |

The largest absolute replay contribution to the SC mismatch contrast is
for Muon bases E4 and E8 (0.0763 and 0.0585), approximately 24% and 22%
of their total mismatch effects. For AdamW-pretrained E8 WikiText, replay
reduces forgetting *more* in the matched arm, so the routing contribution
to mismatch is negative despite positive total mismatch. For WikiText E4
Muon-pretrained, routing contributes positive mismatch while total mismatch
is negative; the fixed-route term therefore more than offsets routing.
The E1 results also show that mismatch does not require a nontrivial router.

The conditional document intervals use 10,000 paired uniform resamples of
the same 1,367 scored D0 documents (1,047,614 scored tokens); 107 recorded
packing entries have zero scored tokens and were verified to contribute
zero. Each replicate recomputes token-weighted means with shared document
multiplicities across conditions and FT seeds. The exact ordered packed D0
content, counts and hashes were checked across all 16 base × dataset eval
sets and all 181 distinct contributing checkpoints. All 24 MoE arm CIs
exclude zero on the positive side, and dense intervals are [0,0]. All
non-dense ΔF_route CIs exclude zero, with the negative E8 WikiText AdamW-base
case noted above. These are unadjusted percentile intervals for conditional held-out-document
variation at fixed fitted LRs, model checkpoints, selections and
interpolation weights. They neither incorporate D1 threshold-selection
uncertainty nor establish significance across pretraining seeds. The full
[arm intervals](../results/cross_sparsity/replay_document_intervals.csv)
and [contrast intervals](../results/cross_sparsity/replay_document_contrasts.csv)
retain full precision and alignment evidence.

### Is the replay premise supported?

The hard D0 marginal load TV across sparse selections ranges approximately
0.019–0.209. Marginal loads can therefore drift considerably, even where
per-token changes are dominated by churn beyond that required by load
redistribution. Base D0–D1 load overlap is about 0.48–0.61 for StarCoderData
and 0.89–0.95 for WikiText; this is consistent with different domain
specialization, but is only an aggregate proxy. Marginal TV, expert load
overlap, and relative expert-update norms cannot prove that the original
expert remains appropriate after optimizing the model. The observed
beneficial intervention is stronger evidence than the overlap proxy itself.

## 6. What the data establish, and what remains open

The current data establish a positive mismatch effect in several regimes,
including dense models, at controlled minimum learning. They do not support
a universal positive effect, a universal increase with sparsity, or a
claim that hard routing explains most of the effect. Paired changes in
instability are more informative about optimizer switching than pooled
across-E balance metrics. In particular, weak pooled balance/maxvio
correlations and the opposing-sign cases are results in their own right.
The existing replay decomposition establishes a positive hard-route effect
conditional on the measured fine-tuned states, with a small relative
contribution overall. It leaves open the relative roles of soft gating,
expert specialization and representation drift.

The evidence has important limitations. Only E8 has three pretrained seeds.
The other sparsities have one base seed and all pilots have three FT seeds,
with LR selection on those seeds. E8's longer horizons are not part of this
common-horizon comparison. Extending the other E settings, replicating
pretraining seeds, and acquiring denser independently decayed endpoints
would distinguish genuine scaling and dataset effects from base and
interpolation noise. E8 has historical hard-router data but no rich soft
checkpoint capture. E1/4/16 have rich eval evidence, not retained model or
optimizer weights at intermediate FT checkpoints. Further soft-probability
analysis requiring unsampled E8 logits or exact new checkpoint interventions
would require approved reruns and storage. All findings use saved artifacts; no new training or forward-pass
evaluations were run.

## 7. Reproducibility and verification

- Existing reviewed exporter at commit `a7e06a7` recomputed the independently
  bracketed new-E D1 LR selections and validated E8 seed-42 source records.
  Every one of 288 chosen endpoints was additionally checked against ORCD
  result/config records by an independent reviewer. Selected checkpoint SHA
  pins, evaluation identities, training file maps and all 18 dataset × horizon
  × seed ordered-batch fingerprints agree across E and both optimizer arms.
  Shared actual schedule is eight warmup steps and rounded 20% decay, with
  batch 65,536 and microbatch 32.
- The [metadata](../results/cross_sparsity/metadata.json) records the export
  and targets, and the raw table includes absolute source paths. New-E
  [combined base manifest](../results/cross_sparsity/base_manifest.json)
  and the built-in historical E8 pins establish model identity. E8 original
  seed-42 LR values were also independently compared against the tracked
  clean pilot summaries. The [checkpoint registry](../CHECKPOINTS.md) maps
  the original saved artifacts.
- Recompute the endpoint analysis locally with
  `python -m scripts.cross_sparsity_endpoints results/cross_sparsity`.
  Independent calculations matched 96 endpoint selections, 32 means/SDs,
  all 4,864 sensitivity rows, and 16 scaling fits to 1e−12. The router
  analysis in `scripts/cross_sparsity_router.py` reads the saved result,
  configuration, base metrics and per-layer JSONL files without loading
  model weights. It validates scored counts/loads, endpoint provenance, and
  interpolation. Raw NPZ spot checks independently verified hard-route
  summaries for representative runs; historical E8 D1 relies on saved
  scored summaries. Independent average-rank correlation calculations
  reproduce all 3,912 saved cell/layer/conditional-seed Spearman rows to
  1e−12. `scripts/cross_sparsity_replay.py` extracts document
  sums and counts from authoritative saved arrays and computes paired
  bootstrap intervals. Independent router/replay aggregates agree.
- The combined targeted regression suite passed (28 tests, including
  nine new endpoint and router tests and three new replay tests).
- The analysis tables, figures, and test files are tracked. Source-only
  intermediate JSONL and document sum caches stay in gitignored `.codex/`;
  their extractors can regenerate them from the registry's ORCD files.
