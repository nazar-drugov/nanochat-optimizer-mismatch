# Endpoint learning–forgetting evidence

**Evidence snapshot: December 2, 2026, 09:22 Eastern.** This report uses
only the final checkpoints of independently decayed fine-tuning runs at
their selected learning rates. It answers the baseline, router diagnostics
and replay questions in [report.tex](../docs/report.tex), without using
intermediate checkpoints as data points.

## 1. Experimental coverage

We compare E=1 (dense control), E=4, E=8 and E=16 at fixed active parameter
count. A = AdamW, M = Muon; the first optimizer pretrained the model,
the second fine-tuned it. All selected FT runs use three paired FT seeds.
The learning rate is selected separately for each dataset, E, optimizer
pair and horizon by minimum mean final D₁ negative log-likelihood.

| E | Pretraining seeds per optimizer | StarCoderData horizons, seed 42 | WikiText horizons, seed 42 |
|---:|---|---|---|
| 1 | 42 | 60, 240, 960, 1,920, 3,200 | 60, 240, 720, 1,920, 3,200 |
| 4 | 42 | 60, 240, 960, 1,920, 3,200 | 60, 240, 720, 1,920, 3,200 |
| 8 | 42, 43, 44 | 60, 240, 960, 1,920, 3,200 | 60, 240, 720, 1,920, 3,200 |
| 16 | 42 | 60, 240, 960, 1,920, 3,200 | 60, 240, 720, 1,920, 3,200 |

At present, 12 of the intended 24 pretraining models are complete: E8 has 6/6, whereas E1, E4 and E16 each have 2/6. The other two E8 pretrained bases also have all five StarCoderData
horizons and the three original WikiText horizons. All four sparsities now have all five independently decayed horizons on each corpus for pretraining seed 42. The final [E16 WikiText pilot](sparsity_long_wikitext_e16.md) finished after the [December 1 snapshot](endpoint_tradeoff_evidence_20261201.html). The 12 new pretraining bases and 768 selected-LR FT records were submitted for replication; none are included yet.
See the [current continuation plan](sparsity_horizon_replication_plan.md)
and [completed E1/E4 StarCoderData analysis](sparsity_long_starcoderdata_e1_e4.md).

All D₀ and D₁ measurements are NLL in nats per scored token.
**Learning** is the decrease in D₁ NLL relative to the base model;
**forgetting** is the increase in D₀ NLL. D₀ is disjoint from the
pretraining LR-validation set and does not select FT LRs. D₁ selects
FT LRs and measures learning; it is not an independent post-tuning test.

## 2. Learning–forgetting trade-off — endpoints only

Each colored point below is a final endpoint at a tested horizon's
D₁-selected LR. Points are linked in **horizon order**, not in order
of their learning values. This is a comparison among separately decayed
runs; the connecting line is not a within-run training trajectory.
Error bars show the sample SD across the three FT seeds conditional on
pretraining seed 42. We show all the finalized horizons, including
1,920 and 3,200 where available.

Across StarCoderData all four architectures now improve learning with longer horizons. WikiText is different: 9/12 E1, 11/12 E4 and all 12/12 E16 paired runs lose learning from 1,920 to 3,200 after LR re-selection. E1 has structurally fixed routing, establishing that this reversal does not require changing routes. At E16, the original 720-step LR yields negative mean learning at 3,200 in three of four arms; independent retuning recovers positive learning but not the 1,920-step peak. See the linked milestone reports for same-LR control comparisons.

### StarCoderData

![StarCoderData: endpoint learning versus forgetting in four optimizer settings](../results/endpoint_evidence_20261202/cross_e_learning_forgetting_starcoderdata.png)

![StarCoderData: learning and forgetting at separately optimized final horizons](../results/endpoint_evidence_20261202/cross_e_endpoint_length_trends_starcoderdata.png)

### WikiText-103

![WikiText-103: endpoint learning versus forgetting in four optimizer settings](../results/endpoint_evidence_20261202/cross_e_learning_forgetting_wikitext103.png)

![WikiText-103: learning and forgetting at separately optimized final horizons](../results/endpoint_evidence_20261202/cross_e_endpoint_length_trends_wikitext103.png)

[Raw selected endpoints and source run paths](../results/endpoint_evidence_20261202/selected_endpoints.csv)
· [Endpoint means and SDs](../results/endpoint_evidence_20261202/endpoint_summary.csv).

## 3. Matched-learning forgetting: the headline 2×2 tables

For each seed's endpoint polyline, retain the paper's definition
**F(ℓ₀) = minimum forgetting at learning ≥ ℓ₀**. Eligible measured
vertices and intersections of neighboring endpoints with the learning
threshold are considered. The intersections are linear interpolation
of endpoint values, not observed models, and no extrapolation is
permitted. Then average the seed-level minima. We do not minimize
a curve of seed means or replace F with the mismatch penalty.

Cross-E thresholds are ℓ₀=1.50 for StarCoderData and ℓ₀=0.25 for
WikiText-103. These lie in the joint seed-level learning range on
the common three-horizon cohort. They are different targets because
the learning scales of the two corpora differ. A vertex at learning
above the target can minimize F, so the statistic is not simply
forgetting at exact equality.

The intersection of all seed-level support intervals is [1.3234, 1.5993] on the original common StarCoderData horizons and [0.1699, 0.3290] on WikiText. Adding all finalized horizons expands the upper bounds to 1.7325 and 0.3686, respectively. All 96 individual base-42 minimum selections (vertices/brackets, interpolation weights, and F) are **identical** with or without the extra finalized horizons. Thus the all-five-horizon tables below also represent the exactly balanced three-horizon comparison. Bold marks lower forgetting within each pretrained-optimizer row. Entries are mean ± sample SD across three paired FT seeds; not confidence intervals.

Mismatch increases F in all eight StarCoderData comparisons and six of eight WikiText comparisons. WikiText Muon-base E1 and E4 are reversals. The dense E1 already exhibits a mismatch effect, so routing is not necessary for mismatch.

### StarCoderData — ℓ₀ = 1.50

#### E = 1

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.6890 ± 0.0120** | 0.7915 ± 0.0119 |
| Muon | 0.9246 ± 0.0104 | **0.8614 ± 0.0048** |

#### E = 4

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.6433 ± 0.0041** | 0.7885 ± 0.0065 |
| Muon | 0.9986 ± 0.0147 | **0.6788 ± 0.0060** |

#### E = 8

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.6564 ± 0.0064** | 0.7722 ± 0.0051 |
| Muon | 0.9132 ± 0.0065 | **0.6499 ± 0.0041** |

#### E = 16

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.5666 ± 0.0141** | 0.8155 ± 0.0124 |
| Muon | 0.7545 ± 0.0213 | **0.6720 ± 0.0070** |

### WikiText-103 — ℓ₀ = 0.25

#### E = 1

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.2154 ± 0.0003** | 0.2517 ± 0.0029 |
| Muon | **0.2578 ± 0.0024** | 0.2623 ± 0.0013 |

#### E = 4

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.1966 ± 0.0018** | 0.2302 ± 0.0020 |
| Muon | **0.2009 ± 0.0009** | 0.2340 ± 0.0038 |

#### E = 8

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.2018 ± 0.0016** | 0.2240 ± 0.0015 |
| Muon | 0.2415 ± 0.0022 | **0.1884 ± 0.0012** |

#### E = 16

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.1983 ± 0.0050** | 0.2516 ± 0.0050 |
| Muon | 0.2108 ± 0.0003 | **0.1842 ± 0.0004** |

### Scaling with sparsity

![Matched-learning forgetting vs log2 expert count](../results/endpoint_evidence_20261202/common_horizons_matched_learning_scaling.png)

Descriptive least-squares slope in nats per token per doubling of E (not a fitted causal law):

| Dataset | Optimizer pair | All E=1,4,8,16 | Sparse E=4,8,16 |
|---|---|---:|---:|
| StarCoderData | AdamW → AdamW | -0.0259 | -0.0383 |
| StarCoderData | AdamW → Muon | +0.0032 | +0.0135 |
| StarCoderData | Muon → AdamW | -0.0371 | -0.1220 |
| StarCoderData | Muon → Muon | -0.0508 | -0.0034 |
| WikiText-103 | AdamW → AdamW | -0.0041 | +0.0009 |
| WikiText-103 | AdamW → Muon | -0.0018 | +0.0107 |
| WikiText-103 | Muon → AdamW | -0.0092 | +0.0049 |
| WikiText-103 | Muon → Muon | -0.0212 | -0.0249 |

The slopes depend strongly on the optimizer pair and on including E1. The data do not support a universal monotonic sparsity effect. [Regression values and R²](../results/cross_sparsity/log2_scaling.csv) · [Joint learning support](../results/endpoint_evidence_20261202/matched_support.csv)

### Replicated E=8 comparison

This separate comparison averages the three FT seeds within each
pretrained base and then summarizes across bases 42, 43 and 44.
The SD here is across **pretrained-base means**, not a pooled SD of
nine supposedly independent models. StarCoderData uses the five
completed horizons for each base; WikiText uses the three original
horizons common to all bases.

#### StarCoderData

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.6270 ± 0.0414** | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | **0.6900 ± 0.0507** |

#### WikiText-103

| Pretraining ↓ / fine-tuning → | AdamW | Muon |
|---|---:|---:|
| AdamW | **0.2053 ± 0.0034** | 0.2266 ± 0.0040 |
| Muon | 0.2423 ± 0.0017 | **0.1906 ± 0.0023** |

![E8 endpoint trade-off with SD of pretrained-base means](../results/endpoint_evidence_20261202/e8_replicated_learning_forgetting.png)

The sample size for model-generalization inference is three independent
pretrained base blocks at E8, one at other E. The exact two-sided sign
test over three base blocks cannot attain p<0.25. The paired document
bootstrap from the approved analysis gives conditional validation
uncertainty, not training-seed significance. No additional FT seeds
were assumed. See [joint D₀/D₁ endpoint bootstrap](../results/router_mechanism/current/threshold_bootstrap/threshold_bootstrap_switches.csv)
and [seed-level minimum selections](../results/endpoint_evidence_20261202/matched_selections.csv).

## 4. Router instability and expert imbalance at matched learning

The spec's instability is the probability that a scored D₀ token is
assigned to a different hard expert from its base-model assignment,
separately for each layer. MaxVio is E × the busiest expert's load
minus one. Both are evaluated on the same matched-learning endpoint
brackets as F. Where a crossing rather than a vertex is selected,
the router metric is interpolated with the same weights; it is not
a new forward pass at an intermediate model.

For the across-E diagnostics use the common three-horizon seed-42
cohort so every architecture has the same support. A point is one
optimizer pair × E mean over FT seeds. E1 has structural zero routing
variation; omit it from sparse correlations. The per-layer rank
correlations are descriptive across the twelve sparse settings,
not independent significance tests.

### StarCoderData: per-layer scatter

![StarCoderData per-layer base-route displacement versus forgetting](../results/endpoint_evidence_20261202/layer_scatter_flip_rate_starcoderdata.png)

![StarCoderData per-layer MaxVio versus forgetting](../results/endpoint_evidence_20261202/layer_scatter_maxvio_starcoderdata.png)

### WikiText-103: per-layer scatter

![WikiText-103 per-layer base-route displacement versus forgetting](../results/endpoint_evidence_20261202/layer_scatter_flip_rate_wikitext103.png)

![WikiText-103 per-layer MaxVio versus forgetting](../results/endpoint_evidence_20261202/layer_scatter_maxvio_wikitext103.png)

### Layer-wise correlations and marginal load shift

![Spearman rho per layer, excluding dense control](../results/endpoint_evidence_20261202/layer_spearman.png)

![Marginal expert load total variation at matched learning](../results/endpoint_evidence_20261202/marginal_load_tv.png)

Across the 12 sparse design cells, the Spearman correlation of **layer-averaged** base-route displacement with F is +0.38 (StarCoderData) and +0.11 (WikiText); for MaxVio it is +0.08 and +0.03; for marginal load TV it is +0.13 and +0.10. These are not averages of the plotted per-layer correlations. The paired mismatch contrasts are more suggestive: Δ displacement and ΔF have descriptive ρ=+0.77 and +0.71 across six pairs, while ΔMaxVio has ρ=+0.09 and +0.14. This is not a training-seed test. E16 Muon-base switches actually reduce displacement despite increasing forgetting; WikiText E4 Muon-base shows the converse. Router imbalance is not a reliable general predictor in these data.

[Per-layer input values](../results/endpoint_evidence_20261202/matched_layer_points.csv) · [Per-layer Spearman](../results/endpoint_evidence_20261202/matched_layer_spearman.csv) · [Marginal load TV](../results/endpoint_evidence_20261202/matched_cell_tv.csv) · [SC per-layer TV scatter](../results/endpoint_evidence_20261202/layer_scatter_tv_starcoderdata.png) · [WT per-layer TV scatter](../results/endpoint_evidence_20261202/layer_scatter_tv_wikitext103.png)

## 5. Route replay: causal effect at endpoint weights

Replay forces original hard assignments on the same D₀ prefixes at
the measured fine-tuned weights, using the current model's soft gates.
The signed quantity R = natural loss − replay loss is positive when
restoring routes helps. F = R + W, where W is forgetting with base
hard routes retained. R/F is reported only when F is meaningfully
positive and describes the specified intervention, not a unique
mediated share independent of weight context.

![Signed replay contribution and fraction of forgetting at matched learning](../results/endpoint_evidence_20261202/matched_replay.png)

The positive matched-learning R/F ratios range from **5.6–12.0%** (StarCoderData) and **2.7–9.2%** (WikiText) across sparse designs. All 24 conditional 95% document-bootstrap intervals exclude zero. These intervals resample shared D₀ documents with fixed selected endpoint brackets and LRs (10,000 draws), not pretrained bases; they cannot establish population-level training significance. For the dense control R is exactly zero.

![Mismatch contrasts in replay and residual forgetting](../results/endpoint_evidence_20261202/matched_replay_switches.png)

The matched-learning switch-minus-match difference in R is positive in 11 of 12 sparse contrasts (the exception is WikiText E8 AdamW-base). Most excess forgetting is nevertheless in the fixed-route residual, and a positive ΔR can coexist with negative ΔF (WikiText E4 Muon-base).

### Replay at all selected final endpoints

These figures use actual independently decayed endpoints. Vertical scales are independent per E. E8 points average pretrained-base means where three bases are available; for WikiText the long-horizon section switches to base 42 only (open markers), so this is not a fully replicated curve.

![StarCoderData signed replay and total forgetting at actual selected endpoints](../results/endpoint_evidence_20261202/actual_endpoint_replay_starcoderdata.png)

![WikiText-103 signed replay and total forgetting at actual selected endpoints](../results/endpoint_evidence_20261202/actual_endpoint_replay_wikitext103.png)

[Matched R, R/F and conditional intervals](../results/endpoint_evidence_20261202/matched_replay_shares.csv) · [Paired ΔR and intervals](../results/endpoint_evidence_20261202/matched_replay_switches.csv) · [Raw actual endpoint replay values](../results/endpoint_evidence_20261202/actual_replay_endpoints.csv) · [Endpoint replay summaries](../results/endpoint_evidence_20261202/actual_replay_cells.csv) · [Input hashes and analysis provenance](../results/endpoint_evidence_20261202/mechanism_provenance.json)

At the common learning targets replay helps on the sparse models, but
the conclusion does not generalize to every endpoint. At 3,200
StarCoderData steps, all 12 E4 runs exhibit adverse signed R. E16 has a striking reversal by base optimizer: all six AdamW-pretrained selected runs show adverse replay, while all six Muon-pretrained runs show positive replay. The long E8 StarCoderData results also include adverse replay. The E4 and E16 WikiText long runs, by contrast, all have positive R (24/24 each).
This is genuine saved-state evidence of route/weight context dependence;
it is not evidence that fixing the routes during training would have
the same effect. Marginal load TV is a check on the appropriateness
of base routes, not proof of causal compatibility.

## 6. What is established, and what remains

1. **Mismatch:** robust in the currently measured StarCoderData cells and replicated E8 base comparison; not universal for WikiText, and present without routers in E1.
2. **Correlation:** base-route displacement provides a stronger signal than imbalance, especially in paired switches, but the weak marginal correlations and counterexamples preclude a general mechanistic law.
3. **Causal replay:** fixing hard assignments at matched-learning endpoints removes a small positive fraction of forgetting in sparse models under this specific intervention. At long horizons the same intervention can harm performance; the effect is context dependent.

These are 672 unique selected final endpoints: 480 base-42 runs across sparsities plus 192 additional E8 base-43/44 runs. The 192 cohort-by-cell-by-horizon summaries include the overlapping seed-42 and three-base E8 cohorts; they are not independent replicates.

Evidence for a positive mismatch effect is conditional on the chosen
learning thresholds, independently tuned LR policy and the observed
pretrained bases. The additional E1/E4/16 pretraining seeds and E8
WikiText long replicas are now queued via their respective coordinators; no uncompleted replica or
unmeasured horizon is imputed here. All plots and tables in this report
use endpoints or statistics interpolated **only between endpoints**.

**Sources:** [Complete original cross-sparsity endpoint analysis](cross_sparsity_matched_learning_and_routing.md)
· [E1/E4 long StarCoderData pilot](sparsity_long_starcoderdata_e1_e4.md)
· [E1 WikiText](sparsity_long_wikitext_e1.md)
· [E4 WikiText](sparsity_long_wikitext_e4.md)
· [E16 StarCoderData](sparsity_long_starcoderdata_e16.md)
· [E16 WikiText](sparsity_long_wikitext_e16.md)
· [Checkpoint registry](../CHECKPOINTS.md)
· [Selected endpoint evidence](../results/endpoint_evidence_20261202/selected_endpoints.csv)
· [Matched-learning cells](../results/endpoint_evidence_20261202/matched_cells.csv).
