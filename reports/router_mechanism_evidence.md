# Optimizer mismatch, routers, and forgetting

**Evidence through November 29, 2026.** A report on the three experiments in
[the study specification](../docs/report.tex). This snapshot uses the completed
cross-sparsity pilot and the existing E=8 replicas. The still-running E=1/4/16 long-horizon
sweeps and follow-on replicas are excluded.

**Later evidence (November 30):** both E1 and E4 StarCoderData long pilots
are now complete. The [supplementary milestone report](sparsity_long_starcoderdata_e1_e4.md)
records independently selected LRs at 1,920 and 3,200, confirms all 24
E1/E4 seed-level F(1.50) values remain unchanged, and shows negative replay
reduction in all 12 selected E4 3,200-step states. The main analysis below
retains its explicitly frozen captured-state cohort.

| Question | What the data say now |
|---|---|
| **1. Does optimizer mismatch worsen the learning–forgetting trade-off, and how does it scale with sparsity?** | Usually, but not universally. At the common endpoint targets, switching increases forgetting in all eight StarCoderData comparisons and six of eight WikiText-103 comparisons. The penalty does not grow monotonically with the number of experts. A penalty also exists in the dense control on StarCoderData. |
| **2. Does mismatch increase instability or imbalance, and do those metrics track forgetting?** | It usually increases displacement from the pretrained hard routes: five of six sparse switch comparisons in each dataset. The exceptions matter. Across settings, changes in displacement track changes in forgetting more closely than changes in MaxVio, a measure of expert overload. This does not establish a causal effect of either metric. |
| **3. Can replaying pretrained routes causally reduce forgetting?** | Yes at the common learning targets. Forcing the original hard assignments recovers **5.6–12.0%** of forgetting on StarCoderData and **2.7–9.2%** on WikiText-103. But it substantially **increases** loss at some long E=8 StarCoderData checkpoints. The causal effect depends on the model state. |

## Design and how to read the figures

**Learning** is the drop in validation negative log-likelihood on the
fine-tuning distribution D₁. **Forgetting** is the increase on the pretraining
distribution D₀. Both are in nats per scored token. **A** is AdamW, **M** is
Muon. The first optimizer pretrained the model, and the second fine-tuned it.
E is the number of experts per layer, with active parameter count held fixed
by design. E=1 is the dense control and disables the routing loss.

**Dataset separation.** The FineWeb-Edu pretraining validation shard
(`shard_01822.parquet`) excludes the 1,881 documents reserved for D₀.
Pretraining LRs are selected on that separate validation set; D₀ is only
logged. The fine-tuning LR selector uses final loss on the held-out D₁
set, averaged over the three FT seeds, never D₀. D₁ therefore serves as
both FT validation and the learning evaluation set, not an independent
post-LR-selection test. The minimum-F analysis below does choose among
already-trained points using D₀; that is distinct from tuning the model.
[Pretraining split protocol](../PRETRAINING_PROTOCOL.md)
· [FT LR-selection code](../scripts/analyze_finetune.py).

For cross-E comparisons, we use one pretrained seed (42) per E × pretraining
optimizer and three paired fine-tuning seeds. Each fine-tuning optimizer and
horizon uses its independently selected D₁ LR. The common pilot endpoints are
60/240/960 steps on StarCoderData and 60/240/720 on WikiText-103. The clean E=8
extension additionally has longer horizons and up to three pretrained seeds.
Those additional runs answer a different replication question and are not
mixed into the seed-42 cross-E comparison. [Raw pilot endpoint table](../results/cross_sparsity/selected_endpoints.csv)
· [E=8 run table](../results/e8/finetune_endpoint_runs.csv)
· [Checkpoint registry](../CHECKPOINTS.md).

## 1. The learning–forgetting trade-off

### What is a defensible common learning target?

Use **ℓ₀=1.50** for StarCoderData and **ℓ₀=0.25** for WikiText-103.
The common endpoint support across all cells and individual seed curves is
[1.3234, 1.5993] and [0.1699, 0.3290], respectively. Both targets are inside
support, so the curves are never extrapolated. We keep the paper's definition:
for each seed curve, **F(ℓ₀) is the minimum forgetting at any learning at least
ℓ₀**. The endpoint curve connects the results of independently decayed runs.
This is not the same as stopping a long run at an intermediate checkpoint.
See [support by sparsity](../results/cross_sparsity/support_per_e.csv) and
[the exact interpolation brackets](../results/cross_sparsity/matched_selections.csv).

### Headline: F(ℓ₀) by optimizer pair

Mean ± sample SD across the three paired fine-tuning seeds. Bold marks the
lower forgetting at each pretrained optimizer within a row.

**StarCoderData, ℓ₀=1.50**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | **0.6890 ± 0.0120** | 0.7915 ± 0.0119 | 0.9246 ± 0.0104 | **0.8614 ± 0.0048** |
| 4 | **0.6433 ± 0.0041** | 0.7885 ± 0.0065 | 0.9986 ± 0.0147 | **0.6788 ± 0.0060** |
| 8 | **0.6564 ± 0.0064** | 0.7722 ± 0.0051 | 0.9132 ± 0.0065 | **0.6499 ± 0.0041** |
| 16 | **0.5666 ± 0.0141** | 0.8155 ± 0.0124 | 0.7545 ± 0.0213 | **0.6720 ± 0.0070** |

**WikiText-103, ℓ₀=0.25**

| E | A → A | A → M | M → A | M → M |
|---:|---:|---:|---:|---:|
| 1 | **0.2154 ± 0.0003** | 0.2517 ± 0.0029 | **0.2578 ± 0.0024** | 0.2623 ± 0.0013 |
| 4 | **0.1966 ± 0.0018** | 0.2302 ± 0.0020 | **0.2009 ± 0.0009** | 0.2340 ± 0.0038 |
| 8 | **0.2018 ± 0.0016** | 0.2240 ± 0.0015 | 0.2415 ± 0.0022 | **0.1884 ± 0.0012** |
| 16 | **0.1983 ± 0.0050** | 0.2516 ± 0.0050 | 0.2108 ± 0.0003 | **0.1842 ± 0.0004** |

![Minimum forgetting at the common learning thresholds, by sparsity and optimizer pair](../results/cross_sparsity/forgetting_by_sparsity.png)

On StarCoderData the sparse switch penalty ranges from **+0.0825 to +0.3198**.
On WikiText, AdamW bases consistently forget more after switching, while
Muon bases reverse at E=1 and E=4 at this target. Those reversals depend on the
target and endpoint interpolation. Restricting to eligible measured endpoints
reverses them too, while leaving the two arms at different learning levels.
The dense result shows that nontrivial routing is not necessary for a mismatch
penalty.

Increasing E helps Muon→Muon relative to dense in both datasets, but the
StarCoderData trend nearly vanishes when comparing only sparse models.
AdamW→Muon is nearly flat across all E, and StarCoderData Muon→AdamW
forgets most at E=4 rather than at E=16. The table fits F against log₂(E).
Entries are changes in nats/token per doubling (all E / sparse E only).

| Dataset | A → A | A → M | M → A | M → M |
|---|---:|---:|---:|---:|
| StarCoderData | −0.0259 / −0.0383 | +0.0032 / +0.0135 | −0.0371 / −0.1220 | −0.0508 / −0.0034 |
| WikiText-103 | −0.0041 / +0.0009 | −0.0018 / +0.0107 | −0.0092 / +0.0049 | −0.0212 / −0.0249 |

These three- or four-point fits summarize the tested designs, not a scaling
law. See [fit values and R²](../results/cross_sparsity/log2_scaling.csv),
[seed-paired F](../results/cross_sparsity/matched_per_seed.csv),
[all endpoint curves](../results/cross_sparsity/endpoint_curves.png), and
[learning-threshold sensitivity](../results/cross_sparsity/threshold_sensitivity.png).
For E=8, see the separate [replicated long-horizon report](starcoderdata_long_main_report.md)
and [endpoint versus within-run analysis](matched_learning_analysis.md).

### How sensitive is the result to the validation sample?

A secondary paired bootstrap resamples D₀ and D₁ documents independently
between distributions, with shared draws across arms, horizons and FT seeds
within each distribution. It recomputes **both** L and F, then reselects the
minimum above the fixed target in each draw. LRs and models remain fixed.
This accounts for uncertainty in the chosen endpoint or crossing, which
the fixed-bracket replay intervals do not. The resampling uses 1,367 D₀
documents, 1,357 StarCoderData D₁ documents, and 627 WikiText D₁ documents.
At the primary targets, the seed-42 cross-E comparisons have complete pair
support in all draws. The lowest three-base E=8 support is 99.96% on
StarCoderData and 100% on WikiText.

| Switch comparison | Target | ΔF | 95% interval with L and F reselected |
|---|---:|---:|---:|
| StarCoderData, E=4 AdamW base | 1.50 | +0.145 | [+0.054, +0.146] |
| WikiText, E=4 Muon base | 0.25 | −0.033 | [−0.039, −0.026] |
| WikiText, E=1 Muon base | 0.25 | −0.004 | [−0.023, +0.018] |
| WikiText, E=1 Muon base | 0.20 | −0.037 | [−0.039, −0.036] |
| WikiText, E=1 Muon base | 0.30 | +0.052 | [+0.028, +0.079] |

All eight StarCoderData contrasts still exclude zero on the positive side at
1.50. The E=4 WikiText Muon-base reversal at 0.25 survives. The E=1 result
at exactly 0.25 is uncertain even conditional on the trained models, though
the sign robustly differs between targets 0.20 and 0.30. For E=16
StarCoderData with an AdamW base, the positive ΔF remains while ΔR at 1.50
is no longer clearly positive under reselection (95% interval
[−0.0117, +0.0339]). At targets near the edge of support, many bootstrap
draws can fail to bracket ℓ₀. We show those support fractions rather than
extrapolating. [2×2 bootstrap estimates](../results/router_mechanism/current/threshold_bootstrap/threshold_bootstrap_arms.csv)
· [Switch contrasts](../results/router_mechanism/current/threshold_bootstrap/threshold_bootstrap_switches.csv)
· [Threshold support by seed](../results/router_mechanism/current/threshold_bootstrap/threshold_bootstrap_coverage.csv)
· [Bootstrap input provenance](../results/router_mechanism/current/threshold_bootstrap/input_provenance.json).

### Does it replicate across pretrained initializations?

At **E=8**, it does for the available endpoint evidence. The corresponding
three-base F(ℓ₀) table (means ± SD across pretrained-base means) uses five
horizons through 3,200 for StarCoderData and the three replicated horizons
through 720 for WikiText:

| Dataset | A → A | A → M | M → A | M → M |
|---|---:|---:|---:|---:|
| StarCoderData, ℓ₀=1.50 | 0.6270 ± 0.0414 | 0.7845 ± 0.0219 | 0.9492 ± 0.0683 | 0.6900 ± 0.0507 |
| WikiText-103, ℓ₀=0.25 | 0.2053 ± 0.0034 | 0.2266 ± 0.0040 | 0.2423 ± 0.0017 | 0.1906 ± 0.0023 |

At the 3,200-step StarCoderData endpoint, the AdamW-base switch adds
0.1217 forgetting **and** 0.0264 learning. The Muon-base switch adds only
0.0096 forgetting while learning 0.0463 less. These are same-step
comparisons, not matched-learning effects. The long WikiText runs do not
yet have the corresponding three-base replication. See
[paired base-level E=8 comparisons](matched_learning_analysis.md)
and the [long-horizon raw learning–forgetting curves](finetuning_mismatch_endpoints.md).

## 2. Router stability, balance, and forgetting

**Displacement** asks whether each scored token changes its hard-routed expert
relative to the base, at each layer. **Adjacent instability** asks whether its
assignment differs at successive observed checkpoints. A route can be
displaced and stable. **MaxVio** asks how much the busiest expert exceeds
uniform load (E × largest load share − 1). **Load TV** captures redistribution
relative to the pretrained loads. Equal marginals can hide many reassigned
tokens. All four should be kept separate.

### Does switching displace more routes?

At the matched endpoint targets, **10 of 12** sparse dataset × E × base
contrasts have increased D₀ displacement. E=16 Muon→AdamW is the exception
in both datasets, with **less displacement despite more forgetting**. WikiText
E=4 Muon→AdamW has the opposite counterexample: **more displacement despite
less forgetting**. Across the six sparse pairwise contrasts in each dataset,
Spearman of switch-induced changes in forgetting with changes in displacement
is **+0.77 and +0.71**, compared with **+0.09 and +0.14** for MaxVio. This is a
paired descriptive comparison, not a significance test over six independent
training experiments. [Exact paired changes](../results/cross_sparsity/router_mismatch_cells.csv)
· [Seed-level pairs](../results/cross_sparsity/router_mismatch_pairs.csv).

At the actual E=8 StarCoderData endpoints, this displacement increase
replicates across all three pretrained bases, both switch directions,
and horizons 960, 1,920 and 3,200. At 3,200 the Muon-base switch changes
D₀ displacement by **+7.0 to +12.6 percentage points** and MaxVio by
+0.231 to +0.510 across bases, yet total forgetting differs by only
−0.0045 to +0.0349 at those equal-step endpoints. On WikiText the
720-step displacement increase replicates, but seed-42 3,200-step
comparisons reverse for both directions (−0.22 and −0.88 percentage
points). Those are same-step checks, with uneven achieved learning.
[All E=8 endpoint effects by pretrained base](../results/router_mechanism/current/full_scalar/e8_switch_at_actual_endpoints.csv).

### Does routing predict forgetting?

These rank correlations compare the 12 sparse optimizer × E cell means per
dataset at the common endpoint learning target. They do not test temporal
prediction within a model.

| D₀ metric versus F | StarCoderData | WikiText-103 |
|---|---:|---:|
| Base-route displacement | +0.38 | +0.11 |
| MaxVio | +0.08 | +0.03 |
| Marginal load TV to base | +0.13 | +0.10 |
| Excess flips beyond marginal load drift | +0.50 | +0.12 |
| Displacement divided by two-marginal chance rate | +0.73 | +0.24 |
| Mean relative expert weight change | +0.17 | +0.20 |
| Cumulative training load CV | −0.36 | −0.15 |

![StarCoderData matched endpoint forgetting versus D₀ router metrics](../results/cross_sparsity/router_scatter_starcoderdata.png)

![WikiText-103 matched endpoint forgetting versus D₀ router metrics](../results/cross_sparsity/router_scatter_wikitext103.png)

The raw D₀ metrics provide **little evidence for a common balance–forgetting
relationship**. Adjusting displacement by chance makes its StarCoderData
association stronger, though the same signal is weak on WikiText. Conditional
within-state or within-run associations are a separate question: cumulative
training drift can make two quantities track one another even if neither
drives the other. [All D₀/D₁ correlations](../results/cross_sparsity/router_correlations.csv)
· [Raw per-layer endpoints](../results/cross_sparsity/router_endpoint_layers.csv)
· [Verified time courses](../results/cross_sparsity/router_timecourse.csv)
· [StarCoderData evolution](../results/cross_sparsity/router_timecourse_starcoderdata.png)
· [WikiText evolution](../results/cross_sparsity/router_timecourse_wikitext103.png).

### Within runs and across independently decayed horizons

The combined audit covers **528 selected-LR runs**, with **4,296 distinct
measured states** after deduplicating shared branches, plus **1,923 clean
seed-42 LR-grid endpoints**. At the original longest pilot horizons, the
median cumulative displacement–F Spearman correlation is 0.993 in both
datasets. To avoid mistaking shared drift for prediction, we compare
forgetting **increments** with routing changes, accounting for D₁ learning
change, exact checkpoint interval, schedule phase and run effects.

| Diagnostic, sparse models | StarCoderData | WikiText-103 |
|---|---:|---:|
| Concurrent displacement slope for ΔF, positive cells | 11/12 | 8/12 |
| Median concurrent slope per +10 percentage points displacement | +0.0393 | +0.0041 |
| Median slope for change in MaxVio (per +0.1) | +0.00074 | +0.00144 |
| Prior-interval displacement change predicting next ΔF, positive cells | 6/12 | 6/12 |
| Holds out a full FT trajectory: displacement improves prediction | 31/60 | 30/60 |
| Same exact LR, adjacent independently decayed horizons, positive displacement slopes | 10/12 | 7/12 |
| Same horizon, adjacent LR grid settings, positive displacement slopes | 34/44 | 29/44 |

Excluding intervals that cross schedule phases preserves the concurrent
sign counts. The lagged median slopes are negative, and the median
improvement in held-out prediction is negligible. The fit holds out
whole trajectories, although its pilot LRs were chosen using the three-seed
pilot. Within the exact-LR
horizon sweep, longer runs often associate route displacement with more
forgetting, more clearly on StarCoderData. This does not show that
displacement drove the change: longer horizons also alter where decay
begins. Replay slopes are less consistent than total-forgetting slopes,
and more variation in horizon or LR does not make MaxVio a reliable
predictor. In particular, E=8 StarCoderData Muon→AdamW has **negative
controlled within-run displacement slopes at 1,920 and 3,200 for all
three pretrained bases**, despite cumulative routes and losses drifting.

![Controlled displacement slopes and held-out trajectory prediction in the full audited cohort](../results/router_mechanism/current/full_scalar/displacement_slopes_and_prediction.png)

*Left: total forgetting and replay-reduction slopes in sparse optimizer
× E cells at the original horizons. Right: positive values mean adding
displacement reduces held-out trajectory RMSE. [All full-cohort association summaries](../results/router_mechanism/current/full_scalar/model_association_summary.csv)
· [E=8 temporal effects by base](../results/router_mechanism/current/full_scalar/e8_temporal_base_signs.csv)
· [Input provenance](../results/router_mechanism/current/full_scalar/input_provenance.json).*

Matching at the **first within-run learning crossing** (1.00 StarCoderData,
0.12 WikiText) gives another counterexample to monotonicity. In the
original-horizon sparse models, the Muon-base switch increases F by
0.296–0.503 nats/token in StarCoderData and 0.083–0.133 in WikiText. The
AdamW-base switch *decreases* F in two of three sparse StarCoderData
settings and all three WikiText settings, despite typically greater
displacement and overload. These are early, often pre-decay states,
with a different target and estimand from endpoint F(ℓ₀). A first crossing
is picked using learning alone for the mechanism analysis; it does not
replace the paper's minimum-forgetting estimand. See
[first-crossing pairs](../results/router_mechanism/current/provisional_model/mismatch_learning.csv)
and [seed-level same-step contrasts](../results/router_mechanism/current/provisional_model/mismatch_step_seed_blocks.csv).

![StarCoderData paired switch-minus-match effects at first crossings of the learning targets](../results/router_mechanism/current/provisional_model/paired_learning_starcoderdata.png)

![WikiText paired switch-minus-match effects at first crossings of the learning targets](../results/router_mechanism/current/provisional_model/paired_learning_wikitext103.png)

### Do the same documents forget when their routes change?

Yes under the **token-weighted** estimand, but not uniformly across
documents. At the original longest endpoints, the median within-state
Spearman between D₀ displacement and F is +0.063 (StarCoderData) and
+0.207 (WikiText). We permute whole document profiles synchronously
within pretraining-loss and length strata, shared across the three FT
seeds. After Holm adjustment across the 24 seed-42 sparse settings,
10/12 and 11/12 of the conditional two-sided tests reject exchangeability
at 0.05. Rejection includes some **negative** coefficients. It is not
evidence of a uniform positive effect.

A separate analysis removes both each document's average and the mean
at each actual checkpoint. The table shows the median coefficient
across 12 sparse optimizer × E cells per dataset, in nats/token per
additional **10 percentage points** of displacement. F=R+W holds for each
fit. The medians of the component coefficients need not add exactly.

| D₀ document test, seed-42 pilot | StarCoderData | WikiText-103 |
|---|---:|---:|
| F, token-weighted, original horizon | +0.206 (12/12 positive) | +0.189 (12/12) |
| R, token-weighted, original horizon | +0.035 (12/12) | +0.022 (12/12) |
| W, token-weighted, original horizon | +0.177 (11/12) | +0.169 (12/12) |
| F, equal weight per document, original horizon | **−0.461** (4/12) | +0.745 (7/12) |
| Incremental F, token-weighted over actual intervals | +0.122 (12/12) | +0.030 (12/12) |
| Incremental F, equal weight per document | +0.011 (6/12) | +0.047 (8/12) |

The token-weighted F association survives the exploratory Holm family
in 23/24 cases under the document-cluster multiplier test. The difference
between weighting schemes is scientifically important: the observation that
*scored tokens* in more displaced documents forget more does not generalize
to a typical *document* in StarCoderData. And most of the conditional
association is with **W**, not replay recovery. Likewise, in paired
switch-minus-match documents more displacement usually accompanies more
forgetting when weighted by tokens, but results are less consistent when
documents get equal weight. That leaves open a common cause, such as
expert-weight or hidden-representation changes.
[Permutation tests](../results/router_mechanism/current/documents/document_permutations.csv)
· [Document and checkpoint fixed-effects fits](../results/router_mechanism/current/documents/document_fixed_effects.csv)
· [Data checks and provenance](../results/router_mechanism/current/documents/input_provenance.json).

![Document and checkpoint fixed-effects slopes under token and equal-document weighting](../results/router_mechanism/current/figures/document_weighting_sensitivity.png)

*Pointwise 95% document-cluster multiplier intervals, conditional on the
model states. The weighting columns have different horizontal scales.*

### What token- and expert-level evidence can distinguish

Each layer's hard displacement directly counts token assignments. The
[per-layer endpoint records](../results/cross_sparsity/router_endpoint_layers.csv)
already show that changes in load and changes in individual assignments are
different. At the tested thresholds, the D₀ load-TV range across individual sparse FT seeds is approximately
**0.019–0.209** (0.022–0.200 across cell means). Pretrained D₀–D₁ hard load overlap is
**0.48–0.61 on StarCoderData** and **0.89–0.95 on WikiText**. This is
consistent with greater domain separation for StarCoderData but does not
prove retained expert specialization. The aggregate expert-update row above
does not tell us which documents rely on the modified experts.

The exact analysis covers **4,296 physical checkpoints**. For the
common seed-42 endpoints, all 288 runs have D₀ hard-route arrays. Of these,
216 have D₁ arrays, because historical E=8 has D₁ marginal summaries
but no exact D₁ routes. E=1 has no routing variation by construction.

The table uses D₀ at the **longest original horizon** (960 SC / 720 WT),
averaging the four optimizer-pair means. Each mean uses three FT seeds.
The terminal interval is the last 96 SC or 72 WT training steps. The
token columns count whether an event happens in *any* layer, except
the first, which requires two or more layers. Macro retention is the
average, over experts and layers, of the fraction of each expert's base
tokens that it still receives. Training CV measures dispersion in
**cumulative fine-tuning assignments**, not validation loads.

| Corpus | E | Base displacement in ≥2 layers | Any terminal flip | Any terminal return to base | Per-expert macro retention | FT load CV |
|---|---:|---:|---:|---:|---:|---:|
| StarCoderData | 4 | 88.1% | 71.6% | 38.8% | 67.8% | 0.087 |
| StarCoderData | 8 | 91.2% | 69.2% | 32.1% | 65.4% | 0.112 |
| StarCoderData | 16 | 97.6% | 79.6% | 30.7% | 56.6% | 0.176 |
| WikiText-103 | 4 | 56.2% | 54.2% | 27.7% | 82.0% | 0.044 |
| WikiText-103 | 8 | 67.1% | 56.0% | 26.2% | 78.6% | 0.090 |
| WikiText-103 | 16 | 82.7% | 62.1% | 24.4% | 72.0% | 0.123 |

![Exact token displacement, late instability, and returns to base routes by sparsity](../results/router_mechanism/current/original_horizons/cross_e_original_horizons.png)

*Each point pools the four optimizer pairs equally. The final intervals
are longer at longer horizons, so terminal flip and return fractions are
not rates per training step. Dashed curves show D₁ where raw routes exist.*

Switching increases D₀ multi-layer displacement and the share of tokens
with any final flip in **all six sparse WikiText comparisons** (all 18
paired FT seeds) and four of six StarCoderData comparisons. Yet at 720
the Muon-base switch reduces total F at E=4 and E=16, and increases it at
E=8. The direction of training load CV follows the **FT optimizer** more
closely than the presence of a switch: across all three original horizons,
Muon FT has lower CV than AdamW FT in **all 108 sparse paired comparisons**.
Switching therefore lowers CV for AdamW bases and raises it for Muon
bases, despite inconsistent directions of ΔF. These comparisons are at the same step;
the arms retain their selected LRs and need not achieve equal learning.

The raw expert table illustrates why load and assignment stability differ.
For E=4 StarCoderData, AdamW→Muon FT seed 1, layer 5 at 960, expert 0
loses 231,291 of its original D₁ assignments and gains 41,158.
Expert 1 gains 195,757 and loses 41,618. Yet each expert received
24.51–25.43% of cumulative training assignments. Near-uniform
training load can coexist with large validation reassignment.
[All horizons, arms and splits](../results/router_mechanism/current/original_horizons/cross_e_horizon_metrics.csv)
· [Paired optimizer contrasts](../results/router_mechanism/current/original_horizons/paired_router_switches.csv)
· [Example layer's raw expert transitions](../results/router_mechanism/current/original_horizons/example_expert_transitions.csv).

### Complete adjacent-checkpoint measurements

[Download the interval table](../results/router_mechanism/current/adjacent/interval_measurements.csv.gz)
for all 528 selected runs. It gives each optimizer pair, LR, pretrained
and FT seed, horizon, actual previous/current checkpoint step, fraction of
scored token-layer assignments that changed, fraction of distinct tokens
that changed in any layer, and the corresponding return, new displacement,
persistent displacement and lateral-flip statistics. The first interval
compares with the actual pretrained base. Fractions are in [0,1]; multiply
by 100 for percentages. There are 4,296 physical D₀ intervals and 1,545
measured D₁ intervals. Historical E8 D₁ stays explicitly unavailable
(blank, not zero); E1 is a measured structural zero. A shared-prefix
physical interval can appear on multiple independently decayed branches:
deduplicate by `physical_interval_id` and `eval_set` for physical-state
statistics, rather than treating repeated branch references as independent.

### Do adjacent flips or expert balance predict the next forgetting increment?

The signs of the **exact adjacent** slopes depend on the architecture.
The entries show positive controlled slopes out of the four optimizer
settings, and prediction improvements when each of the 12 FT trajectories
is held out in turn. The fit controls learning, interval and phase; the
lagged slope uses the preceding measured interval's flips.

| Corpus / E | Same-interval D₀ adjacent flip vs ΔF | Previous interval vs next ΔF | Held-out improvement |
|---|---:|---:|---:|
| StarCoderData / 4 | 2/4 | 2/4 | 6/12 |
| StarCoderData / 8 | 1/4 | 1/4 | 2/12 |
| StarCoderData / 16 | 3/4 | 2/4 | 3/12 |
| WikiText-103 / 4 | 0/4 | 4/4 | 6/12 |
| WikiText-103 / 8 | 2/4 | 2/4 | 2/12 |
| WikiText-103 / 16 | 3/4 | 2/4 | 4/12 |

In long E=8 StarCoderData, the concurrent adjacent slope changes sign
across pretrained bases in every optimizer × horizon cell. Adding
MaxVio alongside adjacent instability also fails to improve predictions
consistently. We do not find a stable incremental predictor from either
imbalance or recent changes alone. D₁ slopes are similarly mixed where
measured. [Concurrent and lagged slopes, both splits](../results/router_mechanism/current/adjacent/original_horizon_slopes.csv)
· [Held-out comparisons](../results/router_mechanism/current/adjacent/original_horizon_heldout.csv)
· [Long E=8 signs by base](../results/router_mechanism/current/adjacent/e8_long_base_signs.csv)
· [Coverage and dense zeros](../results/router_mechanism/current/adjacent/coverage.csv).

### Is forgetting concentrated on documents routed to particular experts?

Using the paired document and checkpoint regression, each document's
**overload exposure** is the average load of its assigned experts relative
to uniform, calculated without that document's own tokens. **Update-norm
exposure** uses the document's base routes to weight expert weight changes.
These are separate from global MaxVio and from cumulative training load.
The table gives positive slope counts for total forgetting in the
12 seed-42 sparse cells per corpus (token-weighted).

| Document predictor | SC, levels | SC, changes | WT, levels | WT, changes |
|---|---:|---:|---:|---:|
| Leave-one-document-out overload exposure | 8/12 | 5/12 | 9/12 | 3/12 |
| Base-route-weighted expert update norm | 4/12 | 4/12 | 12/12 | 12/12 |
| Base-route-weighted cumulative training overload | 8/12 | 1/12 | 3/12 | 0/12 |

WikiText gives a lead: all 12 update-exposure slopes are positive for
both levels and increments, though the corresponding paired
switch-minus-match slopes are positive in only three of six settings.
StarCoderData does not reproduce the level/increment pattern. In both
corpora, greater cumulative training exposure tends to accompany
**smaller**, not larger, forgetting increments. This does not establish
a protective effect of training exposure; the metrics track different
parts of the training dynamics. Meanwhile the document-level adjacent
flip slope is positive in 10/12 StarCoderData and 6/12 WikiText settings
for actual increments. That within-state, within-document comparison is
not the same as predicting *model-wide* increments in the table above.
[Full document exposure and adjacent fits](../results/router_mechanism/current/documents/document_expert_exposure_effects.csv).

Losses are stored per **document**, not per token; none of these analyses
claim a per-token loss correlation. Hard-token trajectory counts are
exact on the scored prefixes, and soft-probability drift is available
only where the historical capture supports it.

## 3. What route replay establishes causally

At each **actual evaluated checkpoint**, rerun the identical D₀ inputs
with the current fine-tuned weights but the base model's hard expert
assignments. The current model still supplies soft gating probabilities.
Define **R = natural loss − replay loss** and **W = replay loss − pretrained
loss**, so F=R+W. Positive R is a causal reduction in loss from the particular
inference-time intervention at those fixed weights, including any downstream
activation changes caused by forcing the routes. It does not show that
freezing routes during training would have the same effect, and it does not
independently manipulate balance. W compares the whole fine-tuned and
pretrained models under the same hard assignments, bundling changes in
weights, soft gate strengths and representations. The decomposition
allocates weight–route interactions differently depending on order.

![Signed replay benefit and optimizer switch-minus-match benefit, with paired document bootstrap intervals](../results/router_mechanism/current/figures/replay_conditional_intervals.png)

*Dots and 95% intervals are conditional on the fitted models, selected LRs
and interpolated learning brackets. A = AdamW, M = Muon. E=1 has exactly zero
hard-route effect and is omitted. A line between endpoints is interpolation
of evaluated replay effects, not an evaluation at an interpolated model.*

**All 24 sparse cells show a positive replay reduction**, with 95% paired
document intervals excluding zero. The largest StarCoderData reduction is
**0.1194** nats/token (E=4 Muon→AdamW, **12.0%** of its forgetting). For
Muon-pretrained StarCoderData, the extra replay benefit of switching is
**+0.0763** at E=4 and **+0.0585** at E=8, about **24% and 22%** of the
respective mismatch penalties. For E=8 AdamW-pretrained WikiText, switching
increases total forgetting by **0.0222** but decreases replay benefit by
**0.00135** (95% conditional interval [−0.00171, −0.00099]). For E=4
Muon-pretrained WikiText, switching increases the replay term but reduces
total forgetting. These cases rule out a universal routing explanation.
[Replay cell estimates and intervals](../results/cross_sparsity/replay_document_intervals.csv)
· [Optimizer contrasts and intervals](../results/cross_sparsity/replay_document_contrasts.csv)
· [Raw R, W and reverse-order values](../results/cross_sparsity/router_matched_cells.csv).

At the **actual 960-step StarCoderData endpoints**, the E=4 Muon-base
switch increases total forgetting by 0.0750, with ΔR=+0.0790 and
ΔW=−0.0041. The E=16 Muon-base switch gives ΔF=−0.1301 despite
ΔR=+0.0138. Both switched arms learn less than their matched arm
(ΔL=−0.0679 and −0.0558). This is a comparison at equal steps, not equal
learning; the signed decomposition matters more than a replay percentage
when the fixed-route and hard-route terms offset. [Actual endpoint and
checkpoint contrasts](../results/router_mechanism/current/provisional_model/mismatch_step_seed_blocks.csv).

At the seed-42 **actual original-horizon endpoints** (960 and 720),
the conditional paired-document replay tests also find positive R in all
24 sparse cells after Holm correction. The separate switch-minus-match
family is mixed: significant positive ΔR in 5/6 StarCoderData and 3/6
WikiText comparisons, significant negative ΔR in one per dataset, and
two WikiText contrasts that do not clear adjusted 0.05. These are not
tests over pretrained seeds.

### A major counterexample at long horizons

**Restoring the old routes can increase loss, not just fail to help.** For
E=8 StarCoderData with a Muon-pretrained model, the table compares
Muon→AdamW with Muon→Muon at the **actual 3,200-step checkpoints**. Each
row averages three paired FT seeds. Δ means switch minus match.

| Pretrained seed | ΔF | ΔR (95% paired document interval) | ΔW |
|---:|---:|---:|---:|
| 42 | −0.0017 | −0.7385 [−0.7504, −0.7267] | +0.7368 |
| 43 | +0.0349 | −1.5321 [−1.5508, −1.5136] | +1.5670 |
| 44 | −0.0045 | −0.0780 [−0.0811, −0.0747] | +0.0735 |

The signed replay benefit is lower for the switched arm in **all nine**
FT pairs at 1,920 and 3,200 steps. At 960, the switch contrast is already
negative for pretrained seeds 43 and 44, but positive for seed 42. At
3,200, the absolute replay reductions
R in the switched arm are **−0.760, −1.690, and −0.356** for bases 42,
43 and 44; the corresponding matched-arm R values are −0.022, −0.158,
and −0.278. All six conditional intervals exclude zero. The adverse ΔR spans
approximately 100%, 100%, and 93% of scored-token weight for bases 42, 43, and 44, respectively, after
averaging each document's contrast across the three paired FT seeds. It is not a handful
of outlier documents. This is a different estimand from seed-42
matched-learning replay, which selects earlier or different-horizon
states. No new counterfactual forward was run for this audit. We verified
that the saved natural/replay/reverse loss arrays reduce to the logged
values on identical scored D₀ documents. Old routes are not necessarily
compatible with the fine-tuned experts and gating probabilities. In this
switched 3,200-step cell, D₀ marginal load TV is 0.178–0.220 across
individual seeds. Neither a low TV elsewhere nor a high TV here
establishes whether the original assignments remain appropriate. These
measurements establish the effect of the implemented replay at those
states, not why it is adverse. Three of three pretrained bases agree in
direction at both long horizons, with exact two-sided sign p=0.25.
At 3,200, the reverse-order contrast ΔR₀ is instead positive for all
three bases (+0.8493, +0.8253, +0.3244). The sign depends on whether we
change hard assignments at pretrained or fine-tuned weights. That is
evidence of an interaction, not a unique optimizer mediation fraction.
![Switch-minus-match replay contrasts in each of the three pretrained E=8 StarCoderData Muon bases](../results/router_mechanism/current/figures/replay_order_e8_starcoderdata.png)

*Points are means over three paired FT seeds. Bars are paired 95% document
intervals at each measured endpoint, not across-base uncertainty.*

[All per-checkpoint conditional replay tables](../results/router_mechanism/current/documents/document_replay_trajectory.csv)
· [Raw per-FT-seed and document prevalence audit](../results/router_mechanism/current/full_scalar/e8_starcoderdata_muon_replay.csv).

The bootstrap uses **10,000** shared draws of **1,367 scored D₀ documents**
(**1,047,614** scored tokens). Each draw recomputes the token-weighted loss
difference with paired documents across replay conditions, optimizer arms and
fine-tuning seeds. It quantifies held-out-document uncertainty, not uncertainty
across training seeds. Reverse-order replay helps assess order dependence.
The two decompositions can differ, so R/F is the share attributable to the
specific intervention, not a unique decomposition into independent causes.

## What the current replication can and cannot settle

The clean common cohort establishes that mismatch can worsen the trade-off,
hard route displacement often increases under switching, and replay recovers a small but detectable fraction of forgetting at the
common learning targets. At some long-run states the intervention is
strongly adverse. The data do **not** show a
universal mismatch penalty, a monotonic sparsity law, a general balance effect,
or a predominantly hard-router mechanism.

There is no need for additional fine-tuning seeds to obtain the paired
document tests, actual-state replay effects, or time-course and horizon
comparisons. For inference over pretrained models, first aggregate the three
fine-tuning seeds within each pretrained base, then report effects and sign
consistency across bases. At three bases, an exact two-sided sign test has
minimum p=0.25, even if all directions agree. Neither thousands of documents
nor repeated checkpoints solve that replication limit. Use the already
approved pretrained-seed extension to check generalization. Isolating the
causal effects of balance versus assignment changes would require a separate
intervention that controls one while varying the other.

**Reproducibility:** [Evidence and reproduction index](../results/router_mechanism/README.md)
· [Detailed verified cross-sparsity analysis](cross_sparsity_matched_learning_and_routing.md)
· [Mechanism methods and test families](router_mechanism_analysis_plan.md)
· [Long-horizon replication design](sparsity_horizon_replication_plan.md)
· [Selected-run manifest](../results/router_mechanism/current/selected_runs.csv)
· [Clean LR-grid manifest](../results/router_mechanism/current/grid_runs.csv).
