# Router dynamics and the optimizer mismatch mechanism — analysis plan

**Approved 2026-11-29.** Harry approved the analysis and significance tests, including per-token and per-expert statistics, using existing three FT seeds rather than relying on additional FT seeds. Analysis of the completed and already-approved
continuation runs in [the study specification](../docs/report.tex),
[common-horizon pilot analysis](cross_sparsity_matched_learning_and_routing.md),
and [long-horizon replication plan](sparsity_horizon_replication_plan.md).
The purpose is to identify which aspects of routing explain forgetting, whether
optimizer mismatch changes those aspects, and what route replay can establish
causally. No new router intervention or training experiment is authorized by
this plan alone.

## 1. Scientific questions and design priorities

The previous correlation table collapsed each curve to one interpolated
minimum-forgetting point, then correlated twelve sparse architecture–optimizer
means. This discards the temporal and document-level variation we collected.
It also mixes architectures, LR schedules and optimizer directions; both
routing and loss can evolve with training even if they have no mechanistic
connection. Selecting the point with minimum F additionally conditions on the
outcome being explained. Those correlations are useful as descriptive
summaries, but insufficient mechanism evidence.

We should study **three distinct sources of variation** and triangulate them.

| Comparison | Question answered | Essential control |
|---|---|---|
| Across documents at the same measured model state | Does the old knowledge that suffers most correspond to inputs whose routes changed or whose experts were heavily updated? | Same document, model state, scored tokens and baseline loss |
| Successive measured checkpoints within a run | Do increments in forgetting coincide with or follow instability or imbalance beyond the effects of learning and training progress? | Same base, LR, dataset, run, checkpoint interval and schedule phase |
| Independently decayed horizons and optimizer switches | Does changing available training time or optimizer regime systematically change the trade-off and the routing contribution? | Same pretrained checkpoint and paired FT seed; matched horizon/learning; distinguish constant-LR and optimal-LR comparisons |

The first question uses thousands of held-out documents and measurements
within the same models, rather than relying entirely on between-model
comparisons. The second exploits actual training trajectories. The third links
both to the optimizer and sparsity effects the paper reports. None of these
observational associations alone identifies a cause. The saved replay
intervention supplies a separate causal contrast at each *actual* evaluated
checkpoint.

## 2. Evidence and a small set of primary metrics

### 2.1 Units of observation and provenance

Build a tidy, verified dataset with keys `(E, corpus, pretrain optimizer,
pretrain seed, FT optimizer, FT seed, exact LR, horizon, checkpoint step,
attempt identity, eval set, layer, document ID)` as appropriate. Keep the
canonical selected-LR curves and each LR sweep distinct. Preserve the actual
schedule phase and LR at each interval. Compare the same scored D0 and D1
prefixes, evaluation content hashes and data-stream fingerprints. Exclude
invalid archived pre-fix fine-tuning runs. Deduplicate *actual* shared-prefix
states within an attempt (checked hard links); do not count repeated short
control branches as extra seeds. For different LR groups, shared step numbers
do not imply identical states. Treat each real pretraining seed and paired FT
seed as experimental units, with measurements nested within their runs.

Current evidence includes per-document D0 normal/replay/reverse losses and
route-flip counts, base losses, D1 losses, expert-update norms and per-layer
loads. Full D0 hard routes support direct adjacent-checkpoint comparisons;
rich E1/4/16 and the new runs have D1 hard IDs and all-scored-token soft
summaries plus a deterministic sample of 8,192 raw logits per split. Historical
E8 D1 hard summaries are usable, but D1 raw hard IDs and historical soft
probabilities are absent. A new raw per-token loss–router association cannot
be calculated from document loss sums. [Capture documentation](finetune_rich_router_capture.md).
Full intermediate FT weights are absent under the agreed storage policy, so
new counterfactual forwards require a separately approved retained-state or
on-the-fly rerun. Keep the hard-router analysis comparable across sparse E;
report rich-only analyses with their actual coverage. E1 is the structural
zero routing and replay control; no correlation of its constant router
metrics is defined.

### 2.2 Primary metrics, computed separately on D0 and D1

Let \(r^\ell_t(x)\) be a token's hard route and \(p^\ell_t\) the marginal
expert-load distribution on the same scored positions. D0 is the primary
mechanism distribution, since F measures D0 loss. D1 is a secondary test of
whether routing changes are specific to the new corpus.

| Metric | Definition | Scientific interpretation |
|---|---|---|
| Base-route displacement | \(\phi^\ell_t=\Pr(r_t^\ell\ne r_0^\ell)\) | Spec's instability; loss of the original assignment |
| Adjacent-checkpoint instability | \(\psi^\ell_k=\Pr(r_{t_k}^\ell\ne r_{t_{k-1}}^\ell)\) | Recent route changes; distinguishes moving routers from stable but displaced routers |
| MaxVio | \(E\max_e p^\ell_{t,e}-1\) | Spec's maximum expert overload (report level and change from base) |
| Marginal load drift | \(\mathrm{TV}(p_t^\ell,p_0^\ell)\) | Distribution of loads changes, even if both distributions are equally balanced |
| Excess flips | \(\phi_t^\ell-\mathrm{TV}(p_t^\ell,p_0^\ell)\) | Assignment changes beyond those required by marginal load redistribution |

Adjacent flips use actual measured states and the elapsed interval. They
cannot reveal all intervening switches or returns. Report matched intervals,
including returns to base routes and persistent displacement (token stayed on
the same non-base expert across successive measured checkpoints). Report
chance-normalized flip rate against independent draws with the observed two
marginals as a sensitivity for comparing E. Do not interpret excess flips
as inherently random.

Secondary diagnostics are prioritized by mechanism: hard-load CV/entropy and
TV to uniform (alternate balance measures); confidence (softmax entropy,
margin, selected probability and its change); paired soft JS/TV from base and
adjacent sampled soft drift; training-load distribution and cumulative token
counts; cross-domain load overlap and base expert-specific update exposure;
router-weight vs hidden-input flip attribution. Use per-layer curves and
predefined early/middle/late groups where relevant. The main model-level
metrics average the ten layers, avoiding treating ten measurements of the
same F as independent observations. Secondary metrics identify mechanisms
worth following up, rather than being an indiscriminate search for high rho.

## 3. Question A — association of routing with forgetting

### A1. Document-level mechanism analysis (highest priority)

The most relevant test of routing-induced forgetting is whether the same D0
documents lose more under changing assignments. For each document d with
nonzero scored token count \(n_d\), compute at each real checkpoint:

\[
 f_d(t)=\frac{\mathrm{NLL\ sum}_{t,d}-\mathrm{NLL\ sum}_{0,d}}{n_d},
 \qquad
 i_d^\ell(t)=\frac{\#\{\text{scored tokens in d whose route changed in layer }
 \ell\}}{n_d}.
\]

Also compute the adjacent version, a layer-average and predefined layer
groups. Separate \(f_d\) into its signed replay and fixed-route terms (Section 5).
This can be done exactly with saved per-document reductions and D0 routes.

1. At each actual checkpoint, plot token-weighted binned means of document
   forgetting vs displacement/adjacent flips; show the distribution and
   sample size of documents, not only the fitted line. Estimate rank
   correlations and slopes across documents, adjusting for base document
   loss and length. Cluster resampling at the document level, since all
   tokens in a document share context. Use equal-document weighting as a
   sensitivity to the token-weighted estimand in the paper.
2. Use a two-way document-within-pretrained-base and checkpoint-state fixed-effect regression to
   isolate whether the *same document* forgets more in states where its route
   changes more than other documents in that state. State effects absorb
   overall progress, LR, horizon, optimizer and E. Report slopes in nats/token
   per 10 percentage points of changed assignments. Estimate separate
   models per corpus, with E and direction comparisons; all records for a
   document/model are dependent. Test the same model on incremental
   per-document forgetting between actual checkpoints.
3. Repeat the association with the **replay reduction per document** and
   the fixed-route forgetting term as separate outcomes. If the document
   displacement association concentrates in the replay term, the routing
   interpretation strengthens. If it appears primarily in fixed-route
   forgetting, route changes are likely tracking broader parameter or
   representation drift. Use the signed outcomes; retain documents for
   which replay worsens loss. With the same covariates, weights and sample,
   the linear association with total forgetting decomposes exactly into
   associations with replay reduction and fixed-route forgetting. Report
   these three slopes together. This quantifies how much of the observed
   document-level association is carried by the intervention contrast.
4. For balance, a global MaxVio is constant within one model state. Test its
   model-level relationship separately (A2/A3). For a document-level
   exposure measure, use the mean overload \(E p^\ell_{t,r_t(x)}-1\) of
   the experts actually assigned to its tokens (compute p excluding that
   document to avoid self-contribution). Compare exposure relative to base
   and the **base-route-weighted expert update norm**, \(\sum_e p^\ell_{0,d,e}
   \rho^\ell_e(t)\), where rho is the saved relative expert weight change.
   Use training-token expert loads as an alternative exposure. This tests
   whether documents depending on heavily modified experts forget even with
   restored routes. D0/D1 overlap and per-expert specialization are supporting
   evidence; they do not prove that a base assignment remains appropriate.

This document analysis is not a model-level causal effect, but it is a much
more direct within-state association than the previous cross-E scatter.
Prediction or uncertainty should be evaluated with disjoint document splits
and held-out models where practical, never with a random split of dependent
checkpoint rows.

### A2. Within-run dynamics

At each selected LR and a fixed horizon, plot synchronized trajectories of
L, F, route displacement, adjacent flips, MaxVio and marginal TV (plus replay
terms). Display natural training step on one axis and natural D1 learning on
another. Mark warmup, stable phase and decay; label LR. The genuine zero
baseline may be plotted, but exclude it as a data point in correlations
because F and base displacement are both structurally zero there.

Report per-trajectory Spearman/Pearson as descriptive diagnostics. High
correlation between two cumulative drift curves can be mechanical, so the
primary temporal analysis is **within-run changes**. At consecutive measured
checkpoints, examine

\[
 \Delta F_k=F(t_k)-F(t_{k-1}),\quad \Delta L_k=L(t_k)-L(t_{k-1}).
\]

Estimate associations with \(\Delta\phi_k\), adjacent \(\psi_k\),
change in imbalance/load drift, and imbalance level at interval start.
Use matched step intervals and schedule phase as controls (our log-spaced
evaluation intervals differ in duration); separately plot rates with elapsed
steps/tokens as denominator. Compare models with and without router terms
at otherwise equal horizon, phase, corpus, E and optimizer setting, accounting
for achieved learning changes and repeated trajectories. For example, a
within-run centered regression for \(\Delta F\) has run intercepts, interval
and phase effects, \(\Delta L\), and the relevant routing increment. Use a
small primary metric set, one at a time and a prespecified joint instability
and balance model. Compare held-out-model prediction against a baseline with
only progress/learning. Apply the same regression to R and W as outcomes
to decompose the linear association, as at document level. Inspect
collinearity and do not include displacement, load TV and excess flips
simultaneously (one is exactly the sum of the other two).
Report partial associations as associations, because
learning is itself affected by the optimizer. A lagged check predicts the
*next* forgetting increment from prior instability/imbalance, controlling
prior F and progress; it tests temporal ordering, not causality. Exclude
intervals crossing decay boundaries from phase-specific estimates or label
them separately.

Finally compare trajectories at a **common grid of learning milestones**
within each horizon, using first upward crossings selected by L alone.
Restrict to common all-seed support, interpolate only between adjacent saved
checkpoints (label as interpolated scalars); compare actual nearest or
bracketing states for sensitivity. Handle falling-learning segments by
reporting them separately. Do not minimize F to choose the mechanism
observation, since doing so can select noise in F. The paper's minimum-F
estimand still appears as the headline trade-off, with a separate Section A3
comparison. Previous within-run targets 1.00 (SC) and .12 (WT) remain useful
for supported horizons, but the WT 60-step cross-E support currently ends
below .12; propose .10 for an all-short-horizon WT comparison, plus a shared
learning grid for longer horizons. Recompute common support with final
replicas before fixing the confirmatory grid; never extrapolate.

### A3. Across independently decayed horizons and LRs

At each seed's actual endpoint, retain F, L and router metrics rather than
averaging across sparsities first. Use the five independently decayed horizons
shared in the approved final experiment. Plot connected endpoints with
horizon markers and exact selected LR labels. Compare successive-horizon
differences in F and routing with the corresponding difference in L.
These are differences between *separately decayed runs*, not time increments
in one run. Stratify same-LR horizon comparisons first, then the independently
D1-selected-LR frontier. The latter also changes LR and is the optimized
policy of scientific interest, but cannot isolate treatment duration.

Importantly, use the full seed-42 LR sweep as secondary evidence. Within
one base/optimizer/dataset and fixed horizon, the sweep supplies controlled
variation in LR (and routing and forgetting) at equal compute. Within exact
LR, the branches supply variation in duration. Compare these slices and
rank associations conditional on learning; report if unstable routes predict
excess forgetting at equal horizon/learning beyond LR. Do not pool divergent
or archived trials or retune on D0/F. Distinguish exploratory LR-grid effects
from selected-LR primary estimates; track conditioning on D1 improvement.

Keep the already-agreed paper definition
\(F(\ell)=\min\{F(H):L(H)\ge\ell\}\) on the endpoint polyline, including
eligible vertices above target and crossings without extrapolation. Use the
previous proposed 1.50/.25 targets when supported, and report sensitivity
across the final common interval. For this specific headline estimate apply
the same selected weights to diagnostic/replay terms. Label virtual points
and actual achieved L. Include exact-equality/first-crossing and measured-only
sensitivity. This tests whether our conclusions are artifacts of minimizing
forgetting or interpolating between sparse horizons. Classify the common
sparsity trends without forcing a monotonic scaling relationship.

## 4. Question B — does optimizer mismatch exacerbate routing effects?

Use explicit paired optimizer-switch contrasts with pretrained optimizer
held fixed, for **each** direction separately. For a metric M (F, instability,
balance, marginal TV, or replay reduction),

\[
 \Delta_{\mathrm{switch}} M(b,s,H,t)
   =M_{\Omega_0\to\bar\Omega_0}(b,s,H,t)
    -M_{\Omega_0\to\Omega_0}(b,s,H,t).
\]

Pair on the same base checkpoint b, FT seed s, corpus, E and horizon.
There are two meaningful comparisons:

- **Same step and horizon:** full effect of using the two independently tuned
  FT optimizer policies at the same token budget. Keep achieved L visible.
- **Same learning:** paired differences at common supported milestones,
  with the interpolation conventions above. This is descriptive of the
  learning–forgetting/routing trade-off, since learning is a post-treatment
  outcome. Report the min-F headline separately.

Make time/learning curves of paired ΔF, Δinstability, ΔMaxVio and ΔTV,
with means and base/FT seed variability. Report signed paired differences by
pretrain direction, corpus and E rather than letting one direction dominate
a pooled mismatch indicator. Compare ΔF vs Δrouting *within* these strata,
and whether Δrouting predicts ΔF beyond ΔL and step. Summarize integrated
paired differences over the common learning support as a robustness measure,
so conclusions do not rest on one target. At document level use paired
switched-minus-matched loss/flip differences with the same document identity;
repeat for replay reduction and residual forgetting.

A mismatch increase in instability or imbalance that does not accompany
excess F, or an increase of F while instability decreases, is a counterexample
to a universal mechanism. Report such cases explicitly. An overall positive
ΔF coupled to more flips is insufficient evidence that flips caused the
penalty. The decomposition below is the relevant direct intervention.

## 5. Question C — quantify the causal contribution

### C1. Existing inference intervention: actual checkpoints

Every completed FT measurement already contains the four D0 evaluations
\(L_{ij}=\mathcal L(\theta_i,r_j)\) for i,j in {0,t}, with identical inputs.
Let

\[
 F=L_{tt}-L_{00},\qquad
 R=L_{tt}-L_{t0},\qquad W=L_{t0}-L_{00},\qquad F=R+W.
\]

R is the saved signed hard-route replay reduction conditional on the fine-tuned
weights and current gate probabilities. The router's forced expert still gets
its current probability. W includes changes in expert, shared and router
weights, representations and soft gating under fixed hard assignment. Replay
measures the effect of restoring all old hard assignments at inference,
including downstream changes in hidden states. It does not establish how
training would have evolved if routes had been fixed. Preserve this precise
interpretation.

1. Plot R, W and F over actual checkpoint steps for each selected-LR run;
   plot natural D0 F and replayed D0 W against **natural** D1 learning. Do
   the same at horizon endpoints. D1 replay is not saved, so the plot cannot
   claim to preserve D1 learning under the intervention. Report signed
   absolute R and share R/F when F is substantially positive; use ratios of
   means and show denominator. Avoid shares when F is near zero or negative.
2. For optimizer switches compute the exact paired decomposition
   \(\Delta F=\Delta R+\Delta W\) at the same step/horizon, and the
   same-bracket scalar estimate at supported matched learning. Keep R/W at
   the original natural-model selection. Do not reoptimize F after replay or
   call an interpolated loss a new replay measurement. If ΔR explains little
   of ΔF, or has the opposite sign, report it: mismatch persists under base
   hard routing. E1 must give R=0 and W=F at every checkpoint (an essential
   negative control).
3. Use per-document sums to estimate R and ΔR with the same D0 document
   resamples across all paired arms/checkpoints and seeds. Report conditional
   bootstrap intervals with token-count denominators and signed outcomes;
   extend the prior endpoint-only bootstrap to actual trajectories. A
   secondary joint independently paired D0/D1 document bootstrap can
   reselect learning-threshold crossings to quantify evaluation-sample
   sensitivity; keep the underlying fitted LRs fixed. Neither interval
   measures uncertainty across pretrained initializations.
4. Use the saved **reverse order** \(R_0=L_{0t}-L_{00}\) and interaction
   \(I=R-R_0=L_{tt}-L_{t0}-L_{0t}+L_{00}\). This tests whether the cost of
   switching routes depends on fine-tuned weights. Report R and R0
   separately; optionally show their average as an order-symmetric
   allocation. Retain the paper's R as primary. Route and weight effects
   are interacting, so a ratio R/F is an intervention-defined share rather
   than a unique causal mediation fraction.

Route replay changes both token assignment and marginal loads. Even a precise
nonzero R cannot distinguish instability from balance or identify the optimizer
mechanism causing route changes. Existing D0/D1 marginal and document exposure
analyses test the specialization assumption supporting replay, but low load TV
alone does not demonstrate unchanged or appropriate experts.

### C2. Proposed follow-up interventions, only if separately approved

The most diagnostic new intervention would separate *who gets which token*
from *how many tokens each expert gets*. We need actual FT states (or execute
these predefined evaluations on-the-fly during selected-LR retraining).
Choose a small, scientifically predeclared subset of E, optimizer directions,
corpora and learning-supported intermediate/final checkpoints after the current
analysis, then validate on distinct seeds. Avoid rerunning the complete LR grid
for this purpose.

At a fixed model state, compare the natural hard assignments with:

| Intervention | Controlled comparison |
|---|---|
| Full base replay | Existing joint hard-assignment and load restoration |
| Load-preserving partial replay | Restore as many base assignments as feasible while holding current per-layer expert counts fixed; quantify residual flips and achieved agreement |
| Marginal-load correction | Move loads toward base distribution, and separately toward uniform, with minimal route edits or matched edit budgets; test against controls with the same number of edits and comparable gate margins |
| Randomized assignment control | Permute selected assignments within a layer/strata while preserving target counts and comparable edit budget; test whether base agreement itself is informative beyond arbitrary forced routing |

An exact constrained assignment (or verified approximation) can enforce per-layer
expert counts and match edit budget/base-agreement as far as feasible. Where
constraints are infeasible, report actual achieved overlap, loads, gate
confidence and the feasible comparison subset. Compare lower vs higher base
agreement at **equal marginal load**; compare different marginal-load targets
at matched edit counts and agreement/gate margins. The resulting causal
contrasts pertain to these explicit routing policies. A baseline-load target
and uniform target answer different balance questions. Use repeated assignment
randomizations and paired D0 docs, keep weights fixed, and evaluate both D0
and D1 to measure the actual intervention's learning trade-off. No arbitrary
forcing of random experts should be interpreted as natural instability.

Next, layer-specific replay restores only one layer or predefined layer groups
while other layers either route dynamically (total downstream effect) or
are clamped to their recorded natural routes (controlled direct effect). Full
joint replay need not equal the sum of layerwise effects; measure interactions
rather than summing. To study soft gating, compare hard replay with a separately
implemented intervention holding gate probabilities as specified (requires new
forward passes, not merely stored samples). Use E1 as structural identity
and no-change replay as an implementation control. A later training intervention
such as a fixed router optimizer or frozen router parameters would address
whether optimizer choice *causes* changes during training; freezing router
parameters still permits inputs to change. Discuss that design separately
if inference interventions warrant it.

## 6. Inference, robustness and reporting

### Proposed significance tests (2026-11-29 discussion)

The unit of inference matters more than the choice of a nominal test.
There are separate conditional-on-model document tests and tests that
generalize over pretrained initializations.

| Estimand | Proposed test | Unit and null hypothesis |
|---|---|---|
| D0 document Spearman association at an actual state | Two-sided, stratified permutation of document router scores, 10,000 draws | Document; no association under exchangeability within predetermined base-loss/length strata |
| Document association across states, with fixed effects | Document-cluster bootstrap or null-centered cluster multiplier test for the regression slope | Complete document profiles; conditional slope = 0 at the evaluated model states |
| Within-run/across-horizon association beyond progress | Fit conditional slopes within trajectories, aggregate paired FT trajectories within each base, assess consistency of base-level signs | Pretraining-seed block; association has no consistent direction across initializations |
| Causal replay R at actual states | Paired D0 document bootstrap, 10,000 draws; null-centered cluster bootstrap if reporting a p-value | Same scored document in each intervention; expected token-weighted replay reduction = 0 |
| Excess causal reduction ΔR under optimizer switch | Shared, paired document bootstrap for conditional contrast; base-level paired sign-randomization/sign test for generalization | Same document, same base and paired FT seeds, then independent pretrained-seed blocks; ΔR = 0 or no directional consistency |

For document permutations, permute synchronized complete document profiles
within a pretrained base and predetermined strata, across all paired states.
Do not independently shuffle the same document at each checkpoint, or shuffle
checkpoints/time labels (the trajectory is autocorrelated and nonstationary).
Exchangeability within strata is an assumption; the adjusted fixed-effect
slope and document-cluster resampling serve as the complementary check. Use
the usual Monte Carlo permutation tail estimate with the observed statistic
included in the denominator. A document test conditions on the trained models.

For replay, the paired statistic is the difference of loss **sums** divided
by the resampled scored-token count, not a mean of per-token or per-document
ratios. Share the same document draw across natural/replay, optimizer arms,
checkpoint times and paired seeds. Test signed absolute R and ΔR; use the
bootstrap of the joint numerator/denominator only for meaningful R/F shares.
An exact label-swap randomization test is not justified merely because two
deterministic inference interventions were evaluated on the same documents.
Use two-sided 95% intervals throughout and a prespecified directional R>0
test if desired (a one-sided 5% test and a two-sided 95% interval have
different cutoffs). Correlation and other signed contrasts are two-sided.

The base-level sign test addresses whether the direction is consistently
positive/negative, while sign-randomization of the mean requires symmetric
or exchangeable signed effects under the null. Three independent paired
base seeds permit only eight sign configurations: minimum attainable
one-sided p=0.125, two-sided p=0.25. Five independent paired bases are the
minimum for attainable one-sided p<.05, and six for two-sided. Three FT
seeds per base are averaged for this generalization rather than counted as
nine independent pretrained replicates. A tight document interval does not
fix the lack of base-level power. Report all seed-level effects even where
formal significance is unattainable. Predeclare a small family of primary
D0 instability/balance metrics and apply Holm correction within the
specified inferential family; layer/time and rich-metric discoveries are
exploratory until replicated.

### Interpretation and robustness

| Proposed mechanism | Result that would strengthen it | Result that would weaken it |
|---|---|---|
| Loss of original routes causes forgetting | Displacement predicts document-level replay reduction and incremental F beyond learning; restoring assignments reduces loss | Association disappears after progress controls or mostly lies in W |
| Load imbalance causes forgetting | MaxVio/load exposure predicts additional F at matched progress, persists after accounting for route displacement, and controlled load interventions help | Little partial association, or load-preserving replay helps much more than load correction |
| Mismatch exacerbates the router component | Within-base switches increase routing instability/imbalance and paired causal ΔR at comparable progress, with consistent direction across seeds | Mismatch changes F while R barely changes or ΔF/ΔR have opposite signs; dense mismatch establishes a separate mechanism |

- Use existing seed42 pilots as exploratory/development data, freeze primary
  metrics, progress controls, thresholds and plots **before** inspecting
  replica outcomes. Use seeds43/44 to check direction/scale and report all
  three pretrained-seed effects after completion. E8's already-known replica
  results are not a fresh holdout. Three pretrained seeds per E and three FT
  seeds per base imply limited population-level inference; preserve seed-level
  pairings and report effect sizes, sign consistency and hierarchical
  descriptive uncertainty. Do not use the numerous checkpoints/layers/tokens
  as independent experimental replicates. Exact paired randomization at n=3
  has limited resolution; conditional document uncertainty addresses a
  different source of variation. Resample documents shared across conditions,
  base/FT seed clusters and complete trajectories as appropriate; state the
  unit and estimand for each interval. Avoid overinterpreting nominal p-values
  across many layers/metrics; report the predeclared primary tests and label
  other findings exploratory (use multiple-comparison control if claiming
  a family of effects).
- Include seed-level raw slopes/contrasts, common support and number of unique
  states/documents, finite/undefined metrics, representative actual-state
  scatter plots and fixed-learning sensitivity. Report D0 and D1 separately;
  normalizing by E or chance is a sensitivity, not a substitute for the
  paper's raw per-layer instability/MaxVio. Check fit stability when omitting
  E1 or one sparse architecture, balancing the number of checkpoints per
  run, selecting same-LR horizons, and restricting to actual checkpoints.
- A meaningful observational result is an association present beyond shared
  progress/LR and consistent within models or across paired documents/seeds.
  A strong pooled rho that vanishes after controlling progress is weak evidence.
  The most compelling mismatch mechanism result is corresponding ΔF, Δrouting
  and positive ΔR on matched comparisons, supported by actual-state replay and
  document heterogeneity. Quantify the often larger ΔW just as explicitly.
  Negative, null and opposite-sign results are part of the evidence, not
  exceptions to remove.

## 7. Execution order and deliverables

| Priority | Work using approved evidence | Output |
|---|---|---|
| 1 | Audit selected-LR trajectories, LR grid, shared-prefix identities, D0/D1 route/document arrays | Validated per-state/per-layer/per-document tables; coverage and token-count audit |
| 2 | Actual-state natural/replay/weight decomposition; per-document displacement and specialization analysis | Paired F/R/W and Δ curves, doc-bootstrap intervals, within-state plots |
| 3 | Within-run increment and lag analyses; learning-milestone comparisons | Per-run and pooled-with-controls slopes, held-out predictive comparisons, time/learning plots |
| 4 | Across-horizon same-LR versus optimal-LR analyses, paired mismatch contrasts and threshold sensitivity | Five-horizon 2×2 results, ΔF/Δrouter/ΔR plots, log-E descriptive trends |
| 5 | Independent seed43/44 validation when current compute finishes | Base-seed-resolved estimates, uncertainty, robustness and negative results |
| 6 | Decide if controlled load/assignment interventions are necessary | Separate experimental plan and retention/compute approval before new forwards or training |

Use compressed document/metric extracts and chunked route-array reads on ORCD;
no need to copy full logits or models locally. Verify exact masks, tokenwise
route IDs, hard/soft reductions, replay arithmetic and original metrics before
analysis. Write unit tests for each new extractor/estimator and obtain
independent review before launching any new analysis jobs. Produce a concise
milestone report and figures/tables at each completed stage. Keep the ongoing
approved long-horizon and seed-replication workflow running while we settle
this analysis design.
