# Optimizer mismatch, router instability, and forgetting — full replicated study

**Final verified evidence, December 5, 2026.** This report answers the three questions in [the experiment specification](../docs/report.tex) using all trained cohorts and verified saved-data analyses, including the complete conditional document statistics. All training and all sixteen planned analysis tasks have completed successfully after recovery of one document-statistics preflight failure.

Table: Study conclusions: rows are the three scientific questions; the second column summarizes the full-cohort evidence.

| Scientific question | Answer from the complete trained cohort |
|---|---|
| 1. Does mismatch worsen the learning–forgetting trade-off; does sparsity amplify it? | Yes on StarCoderData, for both pretraining optimizers and all four architectures. WikiText shows a Muon-base E4 reversal and near-zero E1 effect; mismatch is not universal. The effect need not involve routing (dense control) and is not monotonic in sparsity. |
| 2. Does mismatch destabilize or unbalance routers, and do those statistics correlate with forgetting? | At the endpoint targets, mismatch increases base-route displacement in all 12 sparse optimizer/dataset cells. Mean adjacent-checkpoint disagreement increases in all 36 sparse base-level pairs at matched learning, but time-normalized disagreement increases in only 22/36. Displacement and retention are strong descriptive forgetting correlates; balance and temporal prediction are less consistent. |
| 3. Can restoring base routes causally reduce forgetting? | Yes in many evaluated states, but not universally. 22/24 sparse matched-endpoint cell means are positive; the adverse E8 SC Muon→AdamW mean is driven by base43. Same-weight replay is causal for inference at a fixed state, not a causal mediation estimate of mismatch or an intervention during training. |

## Design and evidence coverage

- 24 pretrained bases: E=1,4,8,16 × AdamW/Muon × seeds 42,43,44. E1 disables router losses; no nontrivial routes. Active parameter count is controlled by design, not every architectural property.
- 1,440 selected fine-tuning endpoints: four optimizer pairs, two datasets, five horizons (SC60/240/960/1920/3200; WT60/240/720/1920/3200), 3 pretrained seeds and 3 paired FT seeds. Independent LR selection for each architecture × pretrain optimizer × FT optimizer × dataset × horizon on seed42 D₁, reused unchanged for 43/44. All 768 new replication endpoints and 1,590 continuation pilot branches exact W&B verified; 60 E16 WikiText seed44 endpoints run by Nazar. [Protocol](../PRETRAINING_PROTOCOL.md), [checkpoint registry](../CHECKPOINTS.md), [pretraining comparison](cross_sparsity_pretraining_replication.md).
- Learning L = decrease in D₁ token-averaged negative log likelihood; forgetting F = increase in D₀ NLL. Pretraining LR-selection validation excludes D₀; D₁ is fine-tuning validation and learning measurement, not a separate independent test after LR selection. Raw losses are not top-1 accuracy (not saved).
- 16,416 measured checkpoint references, 12,203 unique physical states; 2,559 clean seed42 LR-grid endpoints. All D₀ hard routes, 9,452 D₁ hard-route and rich-soft states (2,751 historical E8 state omissions). Study-wide uncertainty unit is a pretrained base, not a FT replicate, document, token, or layer; there are only three independent base blocks per architecture × PT optimizer. Report means and sample SD over three FT-seed-averaged bases; paired sign tests are exact and have minimum attainable two-sided p=.25. Document bootstrap/permutation intervals condition on trained models and do not increase the independent model sample size.

## 1. Learning–forgetting trade-off

**Question 1. To what extent does optimizer mismatch worsen the learning–forgetting trade-off, and how does it scale with sparsity?**

Use the agreed endpoint targets ℓ₀=1.50 SC and .25 WT within full common support [1.4136,1.7039] and [.1728,.3679]. Each curve joins five separately decayed endpoints; minimize F subject to L≥ℓ₀ per FT seed, then aggregate FT and base seeds. Interpolate only between observed points, no extrapolation. Curves below display mean coordinates and error bars; their threshold intersections need not equal the means of seed-specific minima. Blue denotes AdamW pretraining, orange denotes Muon pretraining; solid lines indicate matched fine-tuning and dashed lines indicate mismatch.

### StarCoderData — ℓ₀=1.5
Common learning support [1.4136, 1.7039]. Rows: pretraining optimizer. Columns: FT optimizer.

**E=1**

Table: StarCoderData, E=1: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=1.50 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6705 ± 0.0786 | 0.7920 ± 0.0059 |
| Muon | 0.9629 ± 0.0336 | 0.8595 ± 0.0017 |

**E=4**

Table: StarCoderData, E=4: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=1.50 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6518 ± 0.0158 | 0.7872 ± 0.0201 |
| Muon | 0.9492 ± 0.0445 | 0.6621 ± 0.0161 |

**E=8**

Table: StarCoderData, E=8: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=1.50 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 |
| Muon | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |

**E=16**

Table: StarCoderData, E=16: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=1.50 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.6661 ± 0.0920 | 0.8674 ± 0.0454 |
| Muon | 0.7751 ± 0.0179 | 0.6755 ± 0.0054 |

![StarCoderData endpoint trade-off](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_starcoderdata.png)

### WikiText-103 — ℓ₀=0.25
Common learning support [0.1728, 0.3679]. Rows: pretraining optimizer. Columns: FT optimizer.

**E=1**

Table: WikiText-103, E=1: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=0.25 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2165 ± 0.0030 | 0.2511 ± 0.0099 |
| Muon | 0.2598 ± 0.0071 | 0.2559 ± 0.0108 |

**E=4**

Table: WikiText-103, E=4: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=0.25 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.1943 ± 0.0022 | 0.2320 ± 0.0034 |
| Muon | 0.1953 ± 0.0050 | 0.2064 ± 0.0240 |

**E=8**

Table: WikiText-103, E=8: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=0.25 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2053 ± 0.0034 | 0.2266 ± 0.0040 |
| Muon | 0.2423 ± 0.0017 | 0.1906 ± 0.0023 |

**E=16**

Table: WikiText-103, E=16: minimum endpoint forgetting F(ℓ₀) subject to L ≥ ℓ₀=0.25 (nats/token). Rows are pretraining optimizers and columns fine-tuning optimizers; cells are mean ± SD across three pretrained-seed means (three FT seeds each).

| PT ↓ / FT → | AdamW | Muon |
|---|---:|---:|
| AdamW | 0.2040 ± 0.0146 | 0.2587 ± 0.0101 |
| Muon | 0.2161 ± 0.0061 | 0.1863 ± 0.0049 |

![WikiText-103 endpoint trade-off](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_wikitext103.png)

![Matched forgetting across sparsities](../results/replicated_endpoint_evidence/derived/matched_forgetting_by_sparsity.png)

**Interpretation:** all 24 paired base means on SC have positive mismatch gaps; AdamW-pretrained gaps grow descriptively .1215→.1355→.1575→.2013 with E, whereas Muon-pretrained gaps .1034→.2871→.2591→.0996 are nonmonotonic. WT AdamW bases show positive gaps in all 12 paired base means. WT Muon base E1 +.0039 (mixed signs), E4 −.0112 (2/3 negative), E8 +.0518 and E16 +.0298 (3/3 positive). The dense result excludes the notion that routing is necessary; E effects are not causal isolation of routing. All 144 SC paired runs learn more at 3200 than 1920, while 132/144 WT pairs learn less (E1 27, E4 33, E8/E16 36 each). This is real endpoint deterioration, not a plotting error or proof each within-run curve deteriorates.

### Matched-step endpoints: learning and forgetting separately

The four figures below compare the final states of independently LR-selected and decayed runs at each of the five horizons, not intermediate states within a single run. Each point aggregates nine fine-tunes (three FT seeds for each of three pretrained bases); error bars are sample SD across the three base means. The horizontal axis is logarithmic in optimizer steps. Higher learning is better; lower forgetting is better.

**Muon is generally the better learning optimizer at equal step counts, irrespective of pretraining optimizer.** With AdamW-pretrained models, switching to Muon improves final learning in all 20 SC cells and 16/20 WT cells; with Muon-pretrained models, matching Muon improves learning in all 20 cells on both datasets. This is also true for the dense control. On WT the advantage shrinks at long horizons, with AdamW-pretrained E4/E8 reversing at 3,200 steps and E16 reversing at both 1,920 and 3,200 steps. At E8's original longest horizon, Muon FT adds .0254/.0592 nats/token of learning on SC (AdamW/Muon bases) and .0173/.0550 on WT.

Same-step forgetting is less consistent. The counts below compare cell means within each pretrained optimizer, across four architectures and five horizons per dataset. These are descriptive counts, not independent significance tests.

Table: Matched-step optimizer comparisons. Rows identify dataset and pretraining optimizer; columns count how many of 20 sparsity–horizon configurations favor Muon learning or show increased forgetting under mismatch, respectively.

| Dataset | PT optimizer | Muon FT learns more (of 20) | Mismatch forgets more (of 20) |
|---|---|---:|---:|
| SC | AdamW | 20 | 17 |
| SC | Muon | 20 | 11 |
| WT | AdamW | 16 | 16 |
| WT | Muon | 20 | 8 |

Thus an optimizer switch can improve learning while increasing forgetting (AdamW→Muon), or reduce both learning and forgetting (often Muon→AdamW). Equal-step forgetting alone does not isolate the mismatch penalty; the headline fixed-learning minima above control for the amount learned. These comparisons are conditional on the selected LR protocol, not a common LR across optimizers or horizons.

![StarCoderData final learning versus run length](../results/replicated_endpoint_evidence/derived/endpoint_learning_vs_steps_starcoderdata.png)

![StarCoderData final forgetting versus run length](../results/replicated_endpoint_evidence/derived/endpoint_forgetting_vs_steps_starcoderdata.png)

![WikiText-103 final learning versus run length](../results/replicated_endpoint_evidence/derived/endpoint_learning_vs_steps_wikitext103.png)

![WikiText-103 final forgetting versus run length](../results/replicated_endpoint_evidence/derived/endpoint_forgetting_vs_steps_wikitext103.png)

[All 160 endpoint means and SDs, including absolute D₀/D₁ losses](../results/replicated_endpoint_evidence/derived/endpoint_summary.csv) · [All 1,440 individual fine-tuning endpoints](../results/replicated_endpoint_evidence/derived/selected_endpoints.csv).

### Within-run matched-learning comparisons

The within-run estimand is distinct: minimize F at the lower agreed threshold 1.00 SC/.12 WT across measured states of each scheduled run (including intermediate, not always LR-decayed points). 39/40 cross-architecture/dataset/horizon cohorts support it; E1 WT60 fails common support (.11474). SC Muon-base T60 reverses at E1/4/8, and SC AdamW-base E1 T≥240 reverses (~−.09). WT AdamW-base T240 and T720 reverse at all E, whereas WT Muon-base T≥240 is positive. No cherry-picking, no mixed estimands.

![SC within-run F](../results/router_mechanism/replicated/within-run/within_run_F_starcoderdata.png)
![WT within-run F](../results/router_mechanism/replicated/within-run/within_run_F_wikitext103.png)

[Complete endpoint report and raw losses](replicated_endpoint_evidence.md) · [Within-run report and individual minima](replicated_within_run_and_replay.md).

## 2. Stability, balance, and forgetting

**Question 2. Does fine-tuning with a mismatched optimizer increase router instability or imbalance, and are these changes associated with forgetting?**

Base displacement = fraction of D₀ hard expert assignments differing from base, per layer; adjacent flip = assignments differing between consecutive actual measured states. MaxVio = E × maximum load − 1; load TV = marginal redistribution, not reassignment. Macro retention = average expert's fraction of original tokens retained. Cumulative training load CV is not validation imbalance. Soft gate drift is unavailable for historical E8, so no misleading all-E soft correlation is reported from varying cohorts.

### Router diagnostics versus final training horizon

For Question 2 we display only sparse architectures (E = 4, 8, 16). Each marker is a separately decayed selected-LR run endpoint (or the corresponding run-level adjacent summary), averaged first over the three FT seeds within a pretrained base, then across the three base seeds (error bars are sample SD across base means). All metrics use identical scored D₀ prefixes and average over routing layers. Blue = AdamW pretraining, orange = Muon pretraining; solid = matched, dashed = mismatched.

- **Displacement**: fraction of token-layer assignments that differ from the base at the final checkpoint. A large value can persist after routing has stabilized.
- **Adjacent instability**: if Aᵢ is the fraction of token-layer assignments changing between two consecutive FT checkpoints, the raw mean is Σ Aᵢ / n. The time-normalized observed disagreement is Σ Aᵢ / Σ Δtᵢ, shown per 100 optimizer steps. Both exclude the base→first measurement interval. This is the elapsed-time-weighted mean of Aᵢ / Δtᵢ, **not** the actual number of routing switches per step: changes that occur and revert between measurements are unobserved.
- **MaxVio**: at the final checkpoint, average the layer-wise quantity E × max expert load − 1. Higher means a more overloaded most-used expert.
- **Load TV**: average the layer-wise total variation distance between final and base expert-load distributions, ½ Σₑ |pₜ(e) − p₀(e)|. This measures marginal redistribution, not departure from uniform load.

![SC endpoint displacement versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/displacement_vs_horizon_starcoderdata.png)

![WT endpoint displacement versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/displacement_vs_horizon_wikitext103.png)

#### How long is each adjacent-instability interval?

An interval is the gap between two consecutive saved checkpoints, **not a fixed number of steps**. Checkpoints are roughly log-spaced, so gaps widen through training and then shorten near the end. The schedule depends only on run length: every E, optimizer pair, LR and seed uses the same one, and StarCoderData and WikiText share it at equal lengths. One step is 65,536 training tokens.

Table: Checkpoint schedules by run length. Columns give dataset coverage, training token budget, checkpoint steps, adjacent gaps used, number of gaps and mean gap in optimizer steps; the base-to-first gap is excluded.

| Run length (steps) | Dataset | Training tokens | Checkpoint steps | Interval lengths used (steps) | Intervals | Mean length (steps) |
|---:|---|---:|---|---|---:|---:|
| 60 | SC, WT | 3.9M | 2, 4, 8, 16, 32, 48, 54, 60 | 2, 4, 8, 16, 16, 6, 6 | 7 | 8.29 |
| 240 | SC, WT | 15.7M | 2, 4, 8, 16, 32, 64, 128, 192, 216, 240 | 2, 4, 8, 16, 32, 64, 64, 24, 24 | 9 | 26.44 |
| 720 | WT only | 47.2M | 2, 4, 8, 16, 32, 64, 128, 256, 512, 576, 648, 720 | 2, 4, 8, 16, 32, 64, 128, 256, 64, 72, 72 | 11 | 65.27 |
| 960 | SC only | 62.9M | 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 864, 960 | 2, 4, 8, 16, 32, 64, 128, 256, 256, 96, 96 | 11 | 87.09 |
| 1,920 | SC, WT | 125.8M | 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 1728, 1920 | 2, 4, 8, 16, 32, 64, 128, 256, 512, 512, 192, 192 | 12 | 159.83 |
| 3,200 | SC, WT | 209.7M | 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2560, 2880, 3200 | 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 512, 320, 320 | 13 | 246.00 |

The first gap, from the base model to step 2, is excluded. The last two intervals of every run cover the LR decay (the final 20% of steps). In the figures below, the **left column** averages the changed fraction over these intervals with equal weight, so a 2-step interval counts as much as a 1,024-step one. The **right column** divides the summed changed fractions by the total steps covered (run length − 2), then multiplies by 100.

![SC average adjacent instability versus horizon, both normalizations](../results/router_mechanism/replicated/horizon-diagnostics/adjacent_instability_vs_horizon_starcoderdata.png)

![WT average adjacent instability versus horizon, both normalizations](../results/router_mechanism/replicated/horizon-diagnostics/adjacent_instability_vs_horizon_wikitext103.png)

#### Balance metrics at the final checkpoint

![SC endpoint MaxVio versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/maxvio_vs_horizon_starcoderdata.png)

![WT endpoint MaxVio versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/maxvio_vs_horizon_wikitext103.png)

![SC endpoint load TV versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/load_tv_vs_horizon_starcoderdata.png)

![WT endpoint load TV versus horizon](../results/router_mechanism/replicated/horizon-diagnostics/load_tv_vs_horizon_wikitext103.png)

**Why both adjacent-instability normalizations matter.** Interval lengths vary substantially with the chosen training horizon. The exact intervals are in [the table above the adjacent-instability figures](#how-long-is-each-adjacent-instability-interval). The following averages pool the sparse E, all optimizer settings and all seed pairs equally:

Table: Adjacent routing disagreement by dataset and horizon, averaged equally over sparse architectures, optimizer settings and seeds. Columns report mean checkpoint spacing, the mean changed fraction per interval and observed disagreements per 100 optimizer steps.

| Dataset | Horizon | Mean gap (steps) | Mean fraction changed per interval | Observed disagreements per 100 steps |
|---|---:|---:|---:|---:|
| SC | 60 | 8.29 | .1531 | 1.8479 |
| SC | 240 | 26.44 | .1827 | .6910 |
| SC | 960 | 87.09 | .1960 | .2251 |
| SC | 1,920 | 159.83 | .2019 | .1263 |
| SC | 3,200 | 246.00 | .2175 | .0884 |
| WT | 60 | 8.29 | .0764 | .9215 |
| WT | 240 | 26.44 | .1139 | .4306 |
| WT | 720 | 65.27 | .1372 | .2101 |
| WT | 1,920 | 159.83 | .0731 | .0457 |
| WT | 3,200 | 246.00 | .0456 | .0185 |

On SC the mean disagreement rises with horizon while the normalized rate falls by about 21×; on WT the normalized rate falls by about 50×. Neither metric by itself identifies the instantaneous switching rate. At the same horizon all optimizer arms have the same checkpoint spacing, so normalizing changes the scale but not the sign of any paired mean contrast. For cross-horizon inference, a common observation cadence (or comparisons on matched elapsed gaps and schedule phases) would be preferable; the saved samples cannot reveal intervening reversals.

### Does mismatch itself increase the router metrics?

An arbitrary numeric encoding of the four optimizer settings has no scientific meaning. Instead, within each pretrained optimizer, E, horizon, and base, let Δm be the FT-seed-averaged switch-minus-match difference in router metric m. This compares the two FT optimizers under their separately selected LRs, not a pure optimizer intervention holding LR fixed. Compare both at **equal steps** and at **a common learning threshold**: in the latter, apply each seed's already-verified minimum-F endpoint interpolation weights to the diagnostic, including the whole-run adjacent summaries of the bracket endpoints. A minimum can lie above ℓ₀, so the latter is not necessarily an exactly equal realized L comparison. These are interpolated diagnostic values, not measurements of a hypothetical intermediate model or a full trajectory truncated at ℓ₀.

The tables show **mean Δ / paired-centered correlation r**. Here r is the Pearson correlation with the binary mismatch indicator after centering each matched/switch pair separately; equivalently r = mean(Δm) / √mean(Δm²). Positive means association with increased instability/imbalance, not correlation with a numerical optimizer label. Each direction has 45 sparse base × E × horizon pairs at equal steps and nine sparse base × E pairs at matched learning; the pooled summaries weight these design cells equally and exclude E1. These are descriptive associations, not pooled significance tests. The underlying pretraining models are reused across horizons, and only three independent base replicates support each E-specific contrast. A factorial PT × FT interaction can summarize symmetric mismatch effects, but the directional contrasts below preserve optimizer asymmetry and reversals.

**Equal steps (five independently decayed horizons):**

Table: Matched-step optimizer effects on D₀ routing. Rows are dataset and pretrained optimizer; each metric column gives mean switch-minus-match difference / paired-centered correlation with mismatch, over 45 sparse base–architecture–horizon pairs.

| Dataset | PT | Displacement (pp) | Mean adjacent (pp) | Adjacent / 100 steps | MaxVio | Load TV (pp) |
|---|---|---:|---:|---:|---:|---:|
| SC | AdamW | +5.43 / +.70 | +6.93 / +.90 | +.33 / +.55 | +.14 / +.60 | +3.64 / +.75 |
| SC | Muon | +2.78 / +.35 | +5.45 / +.87 | +.09 / +.42 | +.04 / +.23 | +.10 / +.04 |
| WT | AdamW | +3.19 / +.69 | +2.57 / +.74 | +.17 / +.55 | +.05 / +.77 | +1.05 / +.88 |
| WT | Muon | +.59 / +.16 | +3.05 / +.87 | +.07 / +.75 | −.01 / −.29 | −.16 / −.40 |

**Matched learning (ℓ₀ = 1.50 SC / .25 WT):**

Table: Matched-learning optimizer effects on D₀ routing at ℓ₀=1.50 (SC) and 0.25 (WT). Rows are dataset and pretrained optimizer; each metric column gives mean switch-minus-match difference / paired-centered correlation, over nine sparse base–architecture pairs.

| Dataset | PT | Displacement (pp) | Mean adjacent (pp) | Adjacent / 100 steps | MaxVio | Load TV (pp) |
|---|---|---:|---:|---:|---:|---:|
| SC | AdamW | +5.37 / +.86 | +5.51 / +.93 | −.12 / −.29 | +.17 / +.83 | +3.95 / +.91 |
| SC | Muon | +5.90 / +.83 | +7.80 / +.99 | +.03 / +.69 | +.04 / +.40 | +.49 / +.28 |
| WT | AdamW | +4.05 / +.85 | +3.52 / +.97 | +.28 / +.98 | +.07 / +.85 | +1.29 / +.97 |
| WT | Muon | +1.96 / +.74 | +3.99 / +.97 | −.03 / −.50 | −.01 / −.52 | −.07 / −.26 |

pp = percentage points (applied only to bounded fractions). At equal steps, mean adjacent disagreement increases in 159/180 paired sparse base means, with the same count after time normalization. At matched learning, it increases in all 36/36 paired base means, but only 22/36 for the time-normalized statistic; eight SC and six WT pairs reverse sign. This is possible because optimizer arms reach the minimum F at different endpoint horizon brackets. In contrast, displacement rises in 34/36 matched-learning pairs. MaxVio and load TV show much clearer increases for the switch from AdamW than the reverse switch, especially on WT. This is evidence of an asymmetric optimizer-dependent effect, not a universal worsening of balance.

The direct paired contrast figure below complements the absolute horizon curves: zero means no mismatch effect, and each point compares switch versus match at the common learning threshold within a sparsity. It reveals where the pooled summaries conceal a reversal or a small effect. Error bars are SDs of the three paired base-level differences; E1 is identically zero and omitted.

![Matched endpoint-learning router effects, switch minus match by sparsity](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_router_contrasts.png)

[Endpoint-run diagnostic values](../results/router_mechanism/replicated/horizon-diagnostics/run_horizon_metrics.csv) · [all 160 horizon means and SDs](../results/router_mechanism/replicated/horizon-diagnostics/horizon_summary.csv) · [paired base differences](../results/router_mechanism/replicated/horizon-diagnostics/paired_base_differences.csv) · [E-specific contrasts and exact three-base sign tests](../results/router_mechanism/replicated/horizon-diagnostics/paired_contrasts.csv) · [pooled descriptive correlations](../results/router_mechanism/replicated/horizon-diagnostics/contrast_overview.csv) · [matched-minimum diagnostic values](../results/router_mechanism/replicated/horizon-diagnostics/run_matched_learning_metrics.csv).

At the matched endpoint minima, all six sparse optimizer-switch cells in each dataset have increased D₀ displacement, and 17/18 paired base means per dataset are positive; MaxVio increases in 15/18 SC and 11/18 WT base means. Even when WT E4 Muon-base forgets less, displacement rises. In the E16 Muon-base arms the mean increase is tiny (+.8/+.4 percentage points on SC/WT).

### Cross-condition correlations at fixed learning

Mean ± SD of three base-block Spearman correlations, calculated within base over 12 sparse optimizer/sparsity cell means for absolute F or six paired differences for ΔF:

Table: Matched-learning rank associations with forgetting. Rows are D₀ router diagnostics; columns separate datasets and absolute F versus paired mismatch ΔF. Cells report mean ± sample SD of Spearman correlations across three base-seed blocks.

| D₀ metric | SC F | SC ΔF | WT F | WT ΔF |
|---|---:|---:|---:|---:|
| Base displacement | .543±.169 | .829±.099 | .380±.269 | .657±.099 |
| Mean adjacent disagreement | .776±.049 | .429±.375 | .653±.168 | .619±.066 |
| Time-normalized adjacent disagreement | −.219±.172 | .048±.436 | .506±.096 | .600±.000 |
| MaxVio | .212±.150 | .143±.057 | .219±.192 | .371±.198 |
| Marginal load TV | .273±.225 | .181±.231 | .319±.196 | .333±.132 |
| Churn | .655±.157 | .695±.132 | .382±.250 | .562±.144 |
| Tokens displaced ≥2 layers | .492±.081 | .924±.033 | .382±.280 | .638±.087 |
| Macro expert retention | −.531±.143 | −.848±.087 | −.380±.269 | −.657±.099 |
| Cumulative training-load CV | −.317±.087 | .086±.206 | −.040±.099 | −.238±.165 |
| Expert movement, base-weighted | .091±.183 | .067±.087 | .350±.128 | .714±.000 |

The data favor assignment disruption as a **correlate**, not causal identification. The new whole-run adjacent statistic has strong unadjusted absolute-F rank associations, but on SC these disappear or reverse after time normalization; the SC paired ΔF correlation is also near zero for the normalized statistic. The whole-run averages in this table are interpolated at the same matched-minimum brackets; they are not equivalent to the controlled checkpoint-increment regressions below. [All five updated fixed-learning correlations and base-level values](../results/router_mechanism/replicated/horizon-diagnostics/matched_forgetting_correlations.csv). Per-layer instability and MaxVio are heterogeneous: median of layer-specific mean ρ for SC paired ΔF is .429 vs .010, WT .543 vs .352. The per-layer scatter plots requested in the spec are in the [layer, token and expert supplement](replicated_router_token_expert.md), with all 1,680 per-layer correlations for endpoint and within-run minima and exact seed SDs.

![Per-layer Spearman associations](../results/router_mechanism/replicated/layers/layer_spearman.png)

#### The same correlations with pretraining seeds pooled

The table above ranks conditions separately within each pretraining seed and averages the three correlations. Here the three seeds are ranked together, giving 36 points for F (3 sparsities × 4 optimizer pairs × 3 seeds) and 18 for ΔF (3 sparsities × 2 pretraining optimizers × 3 seeds) in each dataset. In both tables every point is first averaged over the three fine-tuning seeds.

Table: Matched-learning rank associations with forgetting, pretraining seeds pooled. Rows are D₀ router diagnostics; columns separate datasets and absolute F (n = 36) versus paired mismatch ΔF (n = 18). Cells are single Spearman correlations.

| D₀ metric | SC F | SC ΔF | WT F | WT ΔF |
|---|---:|---:|---:|---:|
| Base displacement | .550 | .868 | .384 | .662 |
| Mean adjacent disagreement | .785 | .443 | .660 | .643 |
| Time-normalized adjacent disagreement | −.244 | .096 | .477 | .538 |
| MaxVio | .237 | .086 | .224 | .325 |
| Marginal load TV | .318 | .152 | .307 | .286 |
| Churn | .641 | .787 | .396 | .550 |
| Tokens displaced ≥2 layers | .512 | .911 | .378 | .637 |
| Macro expert retention | −.543 | −.860 | −.380 | −.662 |
| Cumulative training-load CV | −.295 | .057 | −.060 | −.141 |
| Expert movement, base-weighted | .119 | .069 | .396 | .664 |

Pooling changes the correlations little (at most .10 in absolute value) and no conclusion. It does not provide 36 independent observations: the two fine-tuning optimizers share a base model, and seeds repeat the same 12 conditions, which appear as clusters in the figure. A p-value computed from n = 36 or 18 would overstate the evidence, so none is given. The F columns still mix sparsities, and MaxVio and displacement both rise with E.

![Router metrics versus forgetting at matched learning, pretraining seeds pooled. Each point is one pretrained base and optimizer pair averaged over three fine-tuning seeds; the two right columns show mismatched minus matched](../results/router_mechanism/replicated/pooled-correlations/pooled_router_forgetting.png)

[Pooled and per-seed correlations](../results/router_mechanism/replicated/pooled-correlations/pooled_router_forgetting.csv), generated by `python -m scripts.pooled_router_forgetting`.

### Temporal checks are less convincing

To reduce cumulative-progress confounding, model ΔF at actual adjacent intervals using ΔL, run intercepts and interval identity, exclude transition and base-first intervals. For 180 per-base/horizon fits per dataset, SC displacement-change slopes are positive in 148/180 (median +.05444 nats per .1 change); WT 103/180 (+.00166). Adjacent flip slopes 103/180 and 87/180 (medians +.01192, −.00013); MaxVio-change slopes 98/180 and 100/180 (medians +.00043, +.00029). Held-out FT stream predictions improve with adjacent flips only 253/540 and 260/540, essentially no median improvement. Lagged adjacent flips have negative median slopes in both corpora; lagged displacement slopes weak +.00203 SC/−.00191 WT. Do not equate a high endpoint correlation with temporal prediction.

Across separately decayed selected-LR horizons, control ΔL and horizon-pair identity. Base displacement slopes positive 29/36 SC and 21/36 WT (median +.11818 and +.01383). On seed42 same-LR grid comparisons, 10/12 SC and 5/12 WT (median +.24052 and −.00989); weaker balance associations. The dataset effect is important.

![Temporal and held-out tests](../results/router_mechanism/replicated/model/displacement_slopes_and_prediction.png)

At SC960/WT720 all sparse cells have complete hard-route data. Mismatch increases multi-layer displacement and terminal adjacent-any-layer flips in 12/18 paired SC and 18/18 WT base means, but F rises in only 9/18 and 14/18 respectively at equal steps. Muon FT has lower cumulative training load CV than AdamW FT in 258/270 SC and 190/270 WT base/FT seed/horizon pairs. Those pairs share model and prefix structure; do not treat them as independent tests. [Full model report](replicated_router_model_evidence.md) · [Exact all-checkpoint adjacent flips](../results/router_mechanism/replicated/interval-export.csv.gz) · [Token/expert metrics](replicated_router_token_expert.md).

### Conditional document-level evidence

The full-cohort analysis removes document and checkpoint fixed effects and uses 10,000 shared document-cluster multiplier draws, conditional on the trained model states. There are 1,367 scored D₀ documents. Median F slope per .1 of displacement, with positive design × base coefficients in parentheses:

Table: Conditional document-level displacement–forgetting associations. Rows are comparison types; columns separate datasets and document weighting schemes. Cells give median F slope per 0.1 displacement, with positive design–base coefficients out of total fits in parentheses.

| Comparison | SC token-weighted | SC equal document | WT token-weighted | WT equal document |
|---|---:|---:|---:|---:|
| All-horizon levels | +.3501 (36/36) | −.1739 (11/36) | +.1633 (35/36) | +.4268 (20/36) |
| Increment | +.1161 (36/36) | +.0023 (19/36) | +.0235 (35/36) | −.0095 (18/36) |
| Switch minus match | +.1259 (18/18) | +.0501 (13/18) | +.0114 (15/18) | −.1893 (6/18) |

Token-weighted displacement is strongly associated with forgetting of the same documents, particularly on StarCoderData, but the equal-document estimand is much less consistent. For level fits, median R slopes are only +.0271 SC/+.0149 WT, while W slopes are +.3127/+.1480; the associations mostly track fixed-hard-route forgetting, not replay recovery. At the original endpoint, the median within-state Spearman association is .0441 SC and .1827 WT. The seed42 conditional permutation Holm family rejects at .05 in 10/12 SC and 11/12 WT settings (including negatives); later seed results are descriptive, not additional family-adjusted tests. Actual adjacent document flip slopes are positive in 33/36 SC and 18/36 WT incremental fits. Expert movement has positive incremental slopes in 14/36 SC and 30/36 WT; cumulative training-load exposure only 5/36 and 2/36. These are within-document, conditionally measured associations, not causal weight or balance interventions.

![Conditional document displacement associations](../results/router_mechanism/replicated/documents-model/document_displacement_weighting.png)

[Full document report with all fits, permutation results and supporting evidence](replicated_document_inference.md).

## 3. Causal intervention: replay

**Question 3. Can restoring the pretrained routes causally reverse forgetting, and how much of the observed forgetting is accounted for by routing?**

For each actual fitted state, force the base model's hard expert choices on identical D₀ prefixes, hold current weights fixed and retain current soft gates. R = natural loss − replay loss and W = replay loss − base loss, so F=R+W. R is a signed causal effect of the implemented intervention at that state, not an estimate of a training-time router freeze, balance intervention, or causal mediation of optimizer mismatch. Reverse-order replay at pretrained weights can allocate route/weight interaction differently.

### What was measured

- **Replicates.** Every sparsity × optimizer pair × dataset × run length has three pretrained bases (seeds 42–44) and three fine-tuning seeds each, so nine runs. Points in the figures are base means over the three fine-tuning seeds. The three bases are the independent replicates. With E=4/8/16 this gives 36 base-level cells per dataset and run length.
- **Evaluation data.** Replay is measured on D₀ (held-out FineWeb-Edu), using the same 1,047,614 scored tokens from 1,367 documents for every run and checkpoint. This is about half of the D₀ file (1,881 documents, 2,000,142 tokens).
- **No replay on D₁.** The fine-tuning evaluation sets were scored only with the model's own routes (learning and route statistics). Whether restoring base routes costs learning on D₁ is therefore unknown. Fine-tuned weights were not retained for these runs, so measuring it requires rerunning fine-tuning.
- **Gate under replay.** A forced expert's output is scaled by the *current* router's softmax probability for that expert, which can be small. Replay is therefore not a full restoration of the base router.

### Routing-accounted share χ₁ at matched learning

Replay itself is always run on real models. The matched-learning R and F are then linear interpolations between two run lengths, using the weights that give minimum F at learning ≥ ℓ₀; 192 of the 216 sparse values are interpolated and 24 (all SC) are real endpoints. No model was replayed at the interpolated point. Define χ₁ = R/F. Use the same seed-specific minimum-F endpoint brackets as Q1, then average R and F over three FT seeds within each pretrained base and take their ratio. Each point below is one of the three independent pretrained bases; the colored horizontal bar is the ratio of cell-mean R to cell-mean F, not the unweighted mean of ratios. A scatter plot preserves the actual three independent observations better than quartiles from a boxplot. Filled marks/solid bars denote matching, open marks/dashed bars mismatch; shapes identify base seed. Negative χ₁ means restoring the base hard routes worsens loss. There is no clipping to [0, 100%]: this is a signed decomposition, not a nonnegative mediation fraction.

![SC routing-accounted share χ₁ at matched learning](../results/router_mechanism/replicated/horizon-diagnostics/chi1_matched_learning_starcoderdata.png)

![WT routing-accounted share χ₁ at matched learning](../results/router_mechanism/replicated/horizon-diagnostics/chi1_matched_learning_wikitext103.png)

At the base level χ₁ ranges from −68.4% to +14.0% on SC and −22.8% to +9.8% on WT. Almost all positive individual shares are small; all E1 shares are exactly zero. A single base can produce a large negative share, so averaging across bases can hide important heterogeneity.

Table: Matched-learning replay shares by dataset and pretrained optimizer. Columns give mean switch-minus-match χ₁ in percentage points and the number of positive differences among nine sparse architecture–base pairs.

| Dataset | PT | Mean switch-minus-match χ₁ (pp, sparse E) | Positive paired bases (of 9) |
|---|---|---:|---:|
| SC | AdamW | −.96 | 2 |
| SC | Muon | −5.55 | 8 |
| WT | AdamW | +1.64 | 5 |
| WT | Muon | +3.67 | 9 |

Equal-weight mean over three sparse architectures × three pretrained bases, after forming the base-specific ratios. The SC Muon-base mean is negative despite eight positive pairs because of the severe E8 seed43 outlier. WT Muon-base switching consistently increases the routing-accounted share; the AdamW-base pattern is less consistent. Thus mismatch does not universally increase χ₁, even though it mostly increases route displacement.

[Exact base shares and components](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_base_means.csv) · [cell ratios and summary statistics](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_summary.csv) · [switch-minus-match share contrasts](../results/router_mechanism/replicated/horizon-diagnostics/paired_contrasts.csv). The original absolute R (nats/token) table remains available in the [model-level report](replicated_router_model_evidence.md#causal-replay-signed-decomposition).

Dense E1: all R exactly zero. In 22/24 sparse cells the mean is positive, but variation across bases matters; conditional interval significance is not independent-model significance. For SC E8 M→A, base-specific R = +.1026, −.7026, +.0957; it is seed 43's 960-step mean R = −1.1779 over its three FT seeds that makes the 240–960 interpolated minimum adverse. Reverse-order R₀ (changing hard routes at pretrained rather than fine-tuned weights) is +.8915 at that matched seed43 minimum, illustrating order dependence. At actual 1920/3200 endpoints the E8 M→A switch reduces R relative to M→M across all three bases, as the earlier [saved-state replay analysis](router_mechanism_evidence.md#what-route-replay-establishes-causally) showed. WT E16 A→A is driven negative by seed44 (base R +.0123,+.0082,−.0502). The ratio of cell-mean R to cell-mean F ranges from approximately −17.7% to +13.1% on SC and −4.8% to +7.8% on WT; a small positive share does not make routing necessary for mismatch. [Full F/R/W cells and seed statistics](../results/router_mechanism/replicated/matched-router/matched_router_cells.csv), [all exact minimum brackets including reverse-order](../results/router_mechanism/replicated/model/matched_learning_minima.csv), [joint resampled conditional intervals](replicated_within_run_and_replay.md).

![Matched replay with conditional document intervals](../results/router_mechanism/replicated/threshold-bootstrap/matched_replay_conditional.png)

The simultaneous D₀/D₁ paired document bootstrap (10,000 draws) reselects the minimum-F bracket for each draw at the fixed target, conditional on the same fitted models. Every SC mismatch contrast remains positive under conditional 95% intervals; WT E4 Muon-base remains negative (−.0112 [−.0204,−.0003]), WT E1 Muon-base uncertain (+.0039 [−.0163,+.0275]). At the primary targets, minimum paired support fraction .9837 (SC E1 AdamW), all others 1.0. E8 SC M→A has conditional R interval [−.2682,−.0602]; WT E16 A→A [−.0122,−.0076]. These conditional intervals cannot establish that the sign of adverse replay generalizes to new models: both means driven by a single pretrained base, while the matched R of the other two bases is positive. The largest positive share, SC E4 M→A, R/F≈13.1%; its additional R under switching +.0742 accounts for approximately .0742/.2871=25.8% of the matched-learning ΔF under this particular signed decomposition, not a universal causal mediation share.

### Replay at fixed run length

These are the same quantities at each run length, on real endpoints with no interpolation and no learning target. Runs in one panel have the same length and checkpoint schedule, but separately selected learning rates and unequal learning.

Table: Route-replay share at fixed run length. Rows are dataset and run length. Columns give the median and range of χ₁ over 36 sparse base-level cells, the number of cells with R > 0, and the median mismatched-minus-matched change in χ₁ by pretraining optimizer, with the number of positive changes among nine pairs. Shares are in percent and changes in percentage points.

| Dataset | Steps | Median χ₁ | Range of χ₁ | R > 0 | AdamW → Muon minus match | Muon → AdamW minus match |
|---|---:|---:|---:|---:|---:|---:|
| SC | 60 | +6.1 | +0.4 to +9.8 | 36/36 | +0.7 (6/9) | −2.1 (1/9) |
| SC | 240 | +7.9 | −0.6 to +14.4 | 35/36 | +1.9 (7/9) | +4.9 (8/9) |
| SC | 960 | +5.4 | −102.4 to +13.0 | 32/36 | +1.3 (7/9) | +2.4 (7/9) |
| SC | 1,920 | +3.7 | −97.7 to +9.6 | 28/36 | +1.2 (8/9) | +2.7 (6/9) |
| SC | 3,200 | −3.0 | −118.4 to +6.1 | 13/36 | +1.2 (5/9) | +2.7 (6/9) |
| WT | 60 | +3.2 | −3.5 to +8.0 | 35/36 | +1.8 (9/9) | +1.1 (7/9) |
| WT | 240 | +4.6 | −23.5 to +9.7 | 34/36 | −0.1 (4/9) | +2.6 (9/9) |
| WT | 720 | +4.3 | −36.1 to +10.2 | 34/36 | −0.5 (2/9) | +3.5 (9/9) |
| WT | 1,920 | +3.2 | −39.8 to +7.0 | 34/36 | +0.3 (6/9) | +2.7 (9/9) |
| WT | 3,200 | +2.9 | −30.3 to +5.2 | 34/36 | +0.1 (6/9) | +0.4 (7/9) |

![StarCoderData share of forgetting recovered by route replay at fixed run length](../results/router_mechanism/replicated/replay-by-steps/chi1_fixed_steps_starcoderdata.png)

![WikiText-103 share of forgetting recovered by route replay at fixed run length](../results/router_mechanism/replicated/replay-by-steps/chi1_fixed_steps_wikitext103.png)

On SC the median share falls from +7.9% at 240 steps to −3.0% at 3,200, and the range widens to below −100%. Negative cells occur in matched as well as mismatched pairs. Muon-pretrained E16 stays positive at every length. On WT the median stays between +2.9% and +4.6%; the negative cells are AdamW-pretrained E16 seed 44. The table reports medians because single bases dominate several means. Learning rates differ between lengths, so the trend with length is not a pure duration effect.

The same figures for the recovered loss R in nats/token: [SC](../results/router_mechanism/replicated/replay-by-steps/recovered_loss_fixed_steps_starcoderdata.png), [WT](../results/router_mechanism/replicated/replay-by-steps/recovered_loss_fixed_steps_wikitext103.png). [All summary values, including means](../results/router_mechanism/replicated/replay-by-steps/replay_by_steps.csv), generated by `python -m scripts.plot_replay_by_steps`.

The complete replay-trajectory results strengthen the long-horizon counterexample. At the actual endpoints, pointwise paired document 95% intervals identify adverse replay in 0/36, 1/36, 4/36, 8/36 and **23/36** sparse StarCoderData optimizer × E × base cells at 60,240,960,1920,3200. On WikiText the same counts are 1/36, 2/36, 2/36, 2/36, 2/36. Helpful replay is overwhelmingly typical on WikiText but becomes a minority on long StarCoderData runs. These are conditional intervals, not a binomial test over independent models.

![Signed actual-endpoint replay by horizon](../results/router_mechanism/replicated/documents-model/replay_by_horizon.png)

#### Compact version for the paper

![Route replay at fixed run length, compact. Top: share of forgetting recovered, median and interquartile range over nine settings per optimizer pair (three sparsities × three pretrained bases). Bottom: number of the 36 settings per run length where the 95% document-bootstrap interval of R is above zero (helps), below zero (harms) or includes zero (insignificant)](../results/router_mechanism/replicated/replay-by-steps/replay_compact.png)

This combines the two fixed-run-length χ₁ figures and the replay-sign counts. From 240 steps on, Muon → AdamW has the highest median share at every run length in both datasets, and the largest share of the four pairs in 56 of 72 matched sets (same E, base seed, run length and dataset). It is not the highest at 60 steps. It also has the most severe harm: at SC E8 its ratio-of-means share is negative from 960 steps on. The medians hide single bases with shares below −100%, so the full figures remain the reference. Generated by `python -m scripts.plot_replay_compact`.

At E8 SC Muon-base 3,200, switched-minus-matched R is −.7385, −1.5321, −.0780 across bases 42–44, with reverse-order contrasts +.8493,+.8253,+.3244. All six conditional intervals exclude zero. Total forgetting gaps are small (−.0017,+.0349,−.0045), demonstrating interaction rather than a unique mediation fraction. [Full trajectory data and uncertainty](replicated_document_inference.md).

### Scientific conclusion and limitations

- The optimizer mismatch phenomenon extends to MoE models, but is not exclusively MoE-specific, and cannot be summarized by a universal sparsity or training-length law. The dense result is a necessary control.
- More displaced hard-route assignments are a reproducible feature of mismatch at the matched endpoint thresholds. Multi-layer displacement and expert retention show the strongest paired associations; load imbalance and adjacent instability provide less consistent evidence. Temporal/held-out tests do not support a strong universal router-based predictive mechanism.
- The same-state hard-route intervention establishes a signed causal effect on validation loss, but the effect is state and base dependent and may be harmful. It does not isolate the training-time causal effect of stability, balance or optimizer mismatch itself; expert movement, soft gate probabilities and hidden representations remain coupled. Do not call W purely expert-weight forgetting or interpret R/F as a unique mediated fraction.
- With only three independently pretrained bases per condition, use descriptive base SDs, paired sign patterns, and conditional document tests. No claim of definitive population-level significance from many tokens or FT runs. The LR selection is conditional on D₁ and the same validation sample is used to quantify learning. Alternate estimands/thresholds are shown, including reversals and unsupported groups.
- Retention policy intentionally saved rich intermediate evaluation evidence rather than weights/optimizer state at every FT checkpoint. No new counterfactual forward pass is needed for these saved replay tests, but new interventions or complete historical soft metrics would require further approved work and storage.

## Evidence index

- [Full endpoint report](replicated_endpoint_evidence.html) and [1,440 raw endpoints](../results/replicated_endpoint_evidence/derived/selected_endpoints.csv), [288 exact minimum-F brackets](../results/replicated_endpoint_evidence/derived/matched_selections.csv).
- [Within-run minima and conditional replay](replicated_within_run_and_replay.html); [threshold bootstrap](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_switches.csv).
- [Per-layer scatter and token/expert results](replicated_router_token_expert.html); [all exact adjacent intervals](../results/router_mechanism/replicated/interval-export.csv.gz); [layer-specific correlations](../results/router_mechanism/replicated/layers/matched_layer_correlations.csv).
- [Model-level associations](replicated_router_model_evidence.html); [matched-router cells](../results/router_mechanism/replicated/matched-router/matched_router_cells.csv), [matched-router correlations](../results/router_mechanism/replicated/matched-router/matched_router_correlations.csv), [paired router changes](../results/router_mechanism/replicated/matched-router/paired_router_seed_blocks.csv), [within-run controlled slopes](../results/router_mechanism/replicated/model/within_run_slopes.csv), [horizon slopes](../results/router_mechanism/replicated/model/horizon_slopes.csv).
- [Checkpoint registry](../CHECKPOINTS.md), [source and route reduction provenance](../results/router_mechanism/replicated/token_expert_provenance.json), [model provenance](../results/router_mechanism/replicated/local_model_provenance.json).

- [Full conditional document inference](replicated_document_inference.md), [fixed effects](../results/router_mechanism/replicated/documents-model/document_fixed_effects.csv), [permutations](../results/router_mechanism/replicated/documents-model/document_permutations.csv), [replay trajectories](../results/router_mechanism/replicated/documents-model/document_replay_trajectory.csv).

**Operational status:** all 24 pretrained bases, 1,440 selected endpoints, 1,590 new continuation-pilot branches and 768 new replica endpoints are complete and verified. All sixteen scientific analysis tasks exited 0:0 after the docstats identity-guard recovery; remote model and interval outputs agreed with the independently audited local copy exactly or to numerical precision. Five document-statistics tables match remote SHA-256, full coverage and the scalar replay/decomposition checks. No training or analysis jobs remain.
