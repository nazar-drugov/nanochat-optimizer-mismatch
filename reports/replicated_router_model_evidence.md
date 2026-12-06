# Replicated model-level stability, balance and replay

**2026-12-04, 19:20 Eastern.** This milestone uses the full 1,440 selected runs, 16,416 checkpoint references and 21,655 available split-specific physical intervals (15,653 measured, 6,002 dense structural zeros; 2,751 D₁ intervals unavailable), and 2,559 clean LR-grid endpoints. The cluster SSH master disappeared at 19:16; rather than wait, I ran the unchanged reviewed c165774 model and interval-export scripts on the already downloaded verified inputs. No training or extra forward passes. The full cluster document analysis and exact scheduler accounting are not yet verified. See also the [endpoint](replicated_endpoint_evidence.md), [within-run/replay](replicated_within_run_and_replay.md), and [per-layer/token/expert](replicated_router_token_expert.md) reports.

## Definitions and operational measurements

Fix one pretrained model, one fine-tuning run, and one evaluation distribution D (D₀ or D₁). Let I be the set of scored token positions in its fixed, best-fit-packed evaluation set, N = |I|, K the number of expert-routing layers, and E the number of experts per layer. Write rₜ,ₖ(i) ∈ {0, …, E−1} for the expert actually selected by the model at checkpoint t, layer k and scored prefix i. At t = 0 this is the pretrained model. Every comparison uses the same prefix position and same layer, including the same expert indexing within that run. The hard route reflects the model's actual selection rule, argmax(softmax(z) + selection bias), with zero bias when none applies; soft gate probabilities are separate measurements.

### Base displacement

The fraction of scored prefixes assigned to a different expert relative to the pretrained model, averaged equally across routing layers:

```
Bₖ(t) = (1/N) Σᵢ∈I 𝟙[rₜ,ₖ(i) ≠ r₀,ₖ(i)]
B(t)  = (1/K) Σₖ Bₖ(t)
```

In the scalar logs the per-layer quantity is `flip_rate`; its layer mean is `d0_flip_rate` or `d1_flip_rate` in the model analysis. The trainer evaluates the fixed probe at each measured checkpoint, masks to positions with `doc_ids >= 0`, and compares the current and stored base hard assignments elementwise. The saved token reduction independently verifies the layer fraction against `1 − trace(C)/N`, where `C[a,b]` counts positions reassigned from expert a at the base to expert b at the current checkpoint, whenever raw routes exist. B can remain high even if the current routes have stopped changing.

### Adjacent instability

For consecutive **measured checkpoints of the same run** t₋ and t, the fraction changing expert in that observed interval is

```
Aₖ(t₋,t) = (1/N) Σᵢ∈I 𝟙[rₜ,ₖ(i) ≠ rₜ₋,ₖ(i)]
A(t₋,t)  = (1/K) Σₖ Aₖ(t₋,t)
```

The offline reducer reads saved hard route arrays, flattens each layer's packed positions, applies the identical scored-position mask, computes `previous != current`, and averages each layer's Boolean changes over N tokens, then over K layers. The state manifest's `prev_state_id` fixes the actual predecessor along each run, including the base for its first interval; shared physical prefixes are deduplicated when fitting interval models. `adjacent_flip_fraction` in the route export becomes `d0_adjacent_flip`/`d1_adjacent_flip` in the model table. This is the probability of different assignments at the two endpoints of the measured interval; switches that occur and reverse between measurements are unobserved. Interval lengths vary, so the regressions control interval identity and elapsed time as specified below. Base displacement change ΔB = B(t) − B(t₋) can be negative, whereas A is always nonnegative. The offline reduction also distinguishes returns to the base expert, new departures from the base between consecutive measured checkpoints, and changes between two non-base experts. The base→first interval is excluded from the incremental regression fits.

### Marginal load total variation (TV)

Let pₜ,ₖ(e) = (1/N) Σᵢ∈I 𝟙[rₜ,ₖ(i) = e] be the empirical proportion of scored positions assigned to expert e. The reported TV to base is the total variation distance between the two distributions of expert loads:

```
TVₖ(t) = (1/2) Σₑ |pₜ,ₖ(e) − p₀,ₖ(e)|
TV(t)  = (1/K) Σₖ TVₖ(t)
```

Operationally the trainer uses a histogram (`bincount`) of the scored hard expert IDs, divides by N, and computes half the L1 distance to the base histogram; the offline reducer checks these against the marginal sums of the transition counts. `tv` is the layer statistic, `d0_tv`/`d1_tv` its mean. The separate `adjacent_marginal_tv` compares pₜ₋ with pₜ. The model's `delta_d0_tv` predictor is the change in **TV to base**, rather than the distance between consecutive load vectors. TV to the uniform distribution (`load_tv_uniform`) and soft-probability TV are different quantities.

All three metrics are dimensionless fractions in [0,1]; multiply by 100 to express a fraction as a percentage or a difference as percentage points. Since TV is a marginal distance, TVₖ ≤ Bₖ and the analogous adjacent TV is ≤ Aₖ. For example, if two equally sized groups of tokens exchange experts, every token flips (B = 1) while the marginal expert loads are unchanged (TV = 0). Once these new assignments persist, adjacent instability is zero even though base displacement stays one. E=1 gives structural zeros for hard-route B, A and TV.

The full D₀ cohort has exact hard assignments for 12,203 distinct measured states (1,047,614 scored positions per layer); historical E8 D₁ arrays are missing for 2,751 states, so adjacent D₁ measurements there are unavailable, although per-layer saved scalar summaries can supply base-relative metrics. The model analysis averages layer scalars at each physical checkpoint. For the endpoint F(ℓ₀) correlations it applies the same seed-specific interpolation weights to the scalar B and TV as to the selected F bracket; there is no actual interpolated hard route. For within-run increments, ΔB and ΔTV compare the actual adjacent states, and A uses the paired assignments directly. [Trainer scoring and route comparison](../scripts/finetune.py) · [Hard-route metric formulas](../nanochat/finetune_metrics.py) · [Offline token and interval reduction](../scripts/router_mechanism_tokens.py) · [Scalar extraction](../scripts/router_mechanism_extract.py) · [Model interval construction](../scripts/router_mechanism_model.py) · [Adjacent interval data](../results/router_mechanism/replicated/interval-export.csv.gz).

## Does optimizer mismatch increase route instability?

At the primary endpoint F minima (SC1.50 / WT.25), *every one of the six sparse optimizer-switch cells in each dataset* has greater average D₀ displacement. In each dataset 17/18 paired pretraining-base means increase; in contrast MaxVio increases in 15/18 SC and 11/18 WT base means. The full eight-cell F comparison shows positive mismatch gaps on SC, but WT Muon-pretrained E4 reverses and E1 is near zero. The old seed-42 exception of E16 Muon-base displacement does not survive as a cell-average reversal in the complete cohort; the average increased displacement is small there.

| E | SC AdamW PT | SC Muon PT | WT AdamW PT | WT Muon PT |
|---:|---:|---:|---:|---:|
| 4 | +2.4 pp | +8.9 pp | +1.5 pp | +1.2 pp |
| 8 | +4.7 pp | +8.0 pp | +3.1 pp | +4.3 pp |
| 16 | +9.1 pp | +0.8 pp | +7.5 pp | +0.4 pp |

These are matched-learning switch-minus-match differences in the mean layer displacement probability, not adjacent flips. Each arm uses its independently selected-LR endpoint curve and may use a different interpolation bracket. [All paired differences and base-level SD/signs](../results/router_mechanism/replicated/matched-router/paired_router_seed_blocks.csv).

## Correlations of router metrics with forgetting

Spearman ρ is computed separately within each pretraining-seed block using FT-seed means: absolute F over 12 sparse optimizer × E cells (each cell averages its three FT seeds), paired ΔF over six switch-minus-match differences. Mean ± SD across three base blocks. Values in the layer-averaged table differ from the median of per-layer correlations because averaging and ranking do not commute. Dense E1 is excluded. Soft metrics lack complete historical E8 coverage, so we do not report an all-E soft correlation from a smaller changing cohort.

| D₀ metric | SC absolute F | SC paired ΔF | WT absolute F | WT paired ΔF |
|---|---:|---:|---:|---:|
| Base displacement | .543 ± .169 | .829 ± .099 | .380 ± .269 | .657 ± .099 |
| MaxVio | .212 ± .150 | .143 ± .057 | .219 ± .192 | .371 ± .198 |
| Load TV to base | .273 ± .225 | .181 ± .231 | .319 ± .196 | .333 ± .132 |
| Load CV | .207 ± .205 | .124 ± .175 | .200 ± .150 | .257 ± .198 |
| Normalized load entropy | −.420 ± .156 | −.067 ± .144 | −.249 ± .257 | −.067 ± .238 |
| Churn (from saved scalar summaries) | .655 ± .157 | .695 ± .132 | .382 ± .250 | .562 ± .144 |

The more direct assignment changes are stronger correlates than load imbalance, especially ΔF on SC. The per-token ≥2-layer change and per-expert macro retention reinforce this result (SC Δρ +.924 and −.848; WT +.638 and −.657). But these are associations across a few model conditions, and a three-base exact sign test cannot produce a two-sided p below .25. Distinct per-layer plots are in the [token/expert supplement](replicated_router_token_expert.md). [All metrics and coverage](../results/router_mechanism/replicated/matched-router/matched_router_correlations.csv).

## Within-run and across-horizon analysis: a more demanding test

Cumulative displacement and forgetting naturally both increase with training. For incremental tests at actual adjacent checkpoint intervals, exclude the forced base→first measurement and phase-transition intervals; fit ΔF on router increment or adjacent flip, adjusting for ΔL, run intercept and interval identity within each base × optimizer × horizon block. Each coefficient below is in nats/token per .1 change in predictor (for MaxVio, .1 overload). The 180 fits per dataset and metric equal 3 sparse E × 4 optimizer pairs × 5 horizons × 3 bases; overlapping horizons and seeds are not independent experimental units. We count sign agreement, not a pooled binomial p across correlated fits.

| Predictor | SC median slope (positive fits) | WT median slope (positive fits) | SC cells all 3 bases positive | WT cells all 3 bases positive |
|---|---:|---:|---:|---:|
| Adjacent flip | +.01192 (103/180) | −.00013 (87/180) | 9/60 | 4/60 |
| Change in base displacement | +.05444 (148/180) | +.00166 (103/180) | 39/60 | 8/60 |
| Change in MaxVio | +.00043 (98/180) | +.00029 (100/180) | 15/60 | 11/60 |
| Change in load TV | +.00985 (108/180) | +.00218 (100/180) | 12/60 | 9/60 |

Out-of-sample prediction is more stringent: hold out an entire FT-seed stream while fitting the interval-adjusted model. Adjacent flips improve RMSE in 253/540 SC and 260/540 WT sparse folds, with median improvement essentially zero and slightly negative. Displacement change improves SC in 347/540 folds (median +.000409 nats/token RMSE improvement), but WT only 255/540 (median −.0000011). Imbalance-change predictions are no better (248/540 and 236/540). These are conditional held-out FT-stream folds across three trained bases, not independent held-out pretrained models. **So measured adjacent instability does not robustly predict contemporaneous loss increments on held-out FT streams just because endpoint displacement correlates with forgetting.** These predictors themselves use observed adjacent states; the held-out test is not a prospective forecast.

A separate lagged test uses the preceding interval's router metric, controlling current and lagged learning changes, starting forgetting, run and interval identities. For the pooled three-base horizon fits (60 groups/corpus), lagged adjacent flips have median coefficient −.00063 (26/60 positive) on SC and −.00076 (27/60) on WT. Lagged displacement-change slopes are +.00203 (32/60) and −.00191 (20/60). Lagged MaxVio slopes are +.00077 (43/60) and −.00024 (20/60). These estimates offer little consistent temporally predictive evidence; signs are descriptive across design cells. [All controlled and lagged fits](../results/router_mechanism/replicated/model/within_run_slopes.csv).

Across independently decayed horizons, use consecutive selected-LR endpoint pairs, control ΔL and horizon-pair fixed effects. Separately use same-LR seed-42 grid pairs (no confound from changes of LR selection, but only one base). Median slope and positive fits:

| Predictor | SC selected LR (36 base fits) | WT selected LR (36) | SC fixed-LR grid (12) | WT fixed-LR grid (12) |
|---|---:|---:|---:|---:|
| Displacement | +.11818 (29/36) | +.01383 (21/36) | +.24052 (10/12) | −.00989 (5/12) |
| MaxVio | +.00155 (19/36) | +.00211 (23/36) | +.00274 (7/12) | ≈0 (6/12) |
| Load TV | +.00921 (19/36) | +.01043 (19/36) | +.06350 (8/12) | −.02305 (3/12) |

The within-run and across-horizon evidence supports a more consistent displacement–forgetting relationship on SC than WT, but no universal adjacent-instability or balance relationship. Same-LR grid results are exploratory conditional on seed 42. [Within-run base coefficients](../results/router_mechanism/replicated/model/within_run_base_signs.csv), [cross-horizon base coefficients](../results/router_mechanism/replicated/model/horizon_base_signs.csv), [held-out prediction](../results/router_mechanism/replicated/model/heldout_ft_prediction.csv), [complete adjacent checkpoint export](../results/router_mechanism/replicated/interval-export.csv.gz), [fixed-horizon LR grid coefficients](../results/router_mechanism/replicated/model/lr_grid_slopes.csv).

![Displacement slopes and prediction](../results/router_mechanism/replicated/model/displacement_slopes_and_prediction.png)
![StarCoderData state trajectories](../results/router_mechanism/replicated/model/trajectories_starcoderdata.png)
![WikiText state trajectories](../results/router_mechanism/replicated/model/trajectories_wikitext103.png)

The [first-learning-crossing contrasts](../results/router_mechanism/replicated/model/mismatch_learning_seed_blocks.csv) are an exploratory mechanism diagnostic, not the user's minimum-F definition. The [within-run minimum report](replicated_within_run_and_replay.md) gives the latter at the agreed lower targets.

## Causal replay: signed decomposition

R = natural fine-tuned D₀ loss − D₀ loss under the same fine-tuned weights with the pretrained hard routes; W = replay loss − base loss, so F=R+W. R>0 is a causal reduction in loss at the evaluated state. This is not a training-time intervention, does not freeze soft gates, and cannot uniquely identify a mediation fraction because routes and weights interact. The values below use the same minimum-F brackets as the endpoint report, so interpolation describes the evaluated endpoints; no physical interpolated model was evaluated.

| Dataset | E | A→A R | A→M R | M→A R | M→M R |
|---|---:|---:|---:|---:|---:|
| SC | 4 | .0397 ± .0024 | .0450 ± .0020 | .1241 ± .0042 | .0500 ± .0076 |
| SC | 8 | .0394 ± .0019 | .0459 ± .0023 | **−.1681 ± .4629** | .0518 ± .0106 |
| SC | 16 | .0211 ± .0216 | .0106 ± .0542 | .0758 ± .0031 | .0604 ± .0036 |
| WT | 4 | .0078 ± .0011 | .0084 ± .0007 | .0138 ± .0013 | .0061 ± .0003 |
| WT | 8 | .0099 ± .0027 | .0104 ± .0017 | .0190 ± .0068 | .0067 ± .0025 |
| WT | 16 | **−.0099 ± .0350** | .0032 ± .0219 | .0153 ± .0006 | .0084 ± .0002 |

Dense E1: all R exactly zero. In 22/24 sparse cells the mean is positive, but variation across bases matters; conditional interval significance is not independent-model significance. For SC E8 M→A, base-specific R = +.1026, −.7026, +.0957; it is seed 43's 960-step mean R = −1.1779 over its three FT seeds that makes the 240–960 interpolated minimum adverse. Reverse-order R₀ (changing hard routes at pretrained rather than fine-tuned weights) is +.8915 at that matched seed43 minimum, illustrating order dependence. At actual 1920/3200 endpoints the E8 M→A switch reduces R relative to M→M across all three bases, as the earlier [saved-state replay analysis](router_mechanism_evidence.md#what-route-replay-establishes-causally) showed. WT E16 A→A is driven negative by seed44 (base R +.0123,+.0082,−.0502). The ratio of cell-mean R to cell-mean F ranges from approximately −17.7% to +13.1% on SC and −4.8% to +7.8% on WT; a small positive share does not make routing necessary for mismatch. [Full F/R/W cells and seed statistics](../results/router_mechanism/replicated/matched-router/matched_router_cells.csv), [all exact minimum brackets including reverse-order](../results/router_mechanism/replicated/model/matched_learning_minima.csv), [joint resampled conditional intervals](replicated_within_run_and_replay.md).

![Conditional replay](../results/router_mechanism/replicated/threshold-bootstrap/matched_replay_conditional.png)

**Subsequent completion (Dec 5):** remote model and interval jobs were verified against all 27 local output files; all agreed exactly or to floating-point precision. Final document analysis and accounting are complete. See the [document inference report](replicated_document_inference.md) and [final consolidation](replicated_router_mechanism_evidence.md).
