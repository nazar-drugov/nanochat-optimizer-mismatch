# Replicated within-run learning and conditional replay evidence

**2026-12-04, 17:50 Eastern.** All 1,440 selected fine-tuning runs and 16,416 measured checkpoint references have been reduced, with 12,203 distinct physical states. The document-level threshold bootstrap has completed; the full adjacent-token/expert and model-level analyses are still in flight. This is a supplement to the [complete endpoint report](replicated_endpoint_evidence.md), not a replacement for the final mechanism analysis.

## Within-run F versus endpoint F

The endpoint report uses ℓ₀=1.50 (StarCoderData) and .25 (WikiText) on separately decayed endpoints. Here we use the distinct, agreed lower targets **1.00 and .12**, respectively, on the measured trajectory of each independently scheduled run. Within each seed trajectory, compute the exact piecewise-linear minimum forgetting subject to reaching the threshold. Aggregate first over the three FT seeds, then the three pretraining bases. Intermediate checkpoints may not have decayed LR; comparisons across horizons share some physical prefixes and are not independent models. The different thresholds and schedules make these estimands complementary rather than interchangeable.

![StarCoderData within-run minimum forgetting](../results/router_mechanism/replicated/within-run/within_run_F_starcoderdata.png)

![WikiText within-run minimum forgetting](../results/router_mechanism/replicated/within-run/within_run_F_wikitext103.png)

All 39 of the other sparsity–dataset–horizon comparisons support the targets. The E1 WikiText 60-step comparison does not (common maximum learning .11474 < .12); neither optimizer comparison is reported there. An independent audit recomputed all 1,404 supported minima, 702 paired differences, endpoint provenance, and all 16,416 schedule references without discrepancy. No minimum uses the step-zero interpolation bracket.

**Negative and reversed findings:** StarCoderData Muon-pretrained T=60 mismatch reduces F at E1/E4/E8 (−.105/−.174/−.222) but increases it at E16 (+.050). At T≥240, E1 AdamW-pretrained mismatch reduces F by about .09, whereas E1 Muon-pretrained mismatch increases it markedly; the lower-learning minimum can occur at a high-forgetting checkpoint before LR decay. E4/E16 AdamW-pretrained T960 also reverse. WikiText AdamW-pretrained mismatch reduces F at T240 and T720 at every sparsity; long-horizon gaps are mostly near zero. WikiText Muon-pretrained T≥240 are positive, including settings where the endpoint threshold shows a small or negative gap. These results limit any universal optimizer-mismatch claim and underscore the need to separate estimands.

[All within-run F summaries with error bars](../results/router_mechanism/replicated/within-run/within_run_summary.csv) · [1,404 individual minima](../results/router_mechanism/replicated/within-run/within_run_selections.csv) · [702 paired contrasts](../results/router_mechanism/replicated/within-run/within_run_pairs.csv).

## Conditional replay evidence at endpoint targets

R = original-route replay loss reduction, i.e. natural D₀ loss minus base-route replay D₀ loss at the same model state. Positive R means replay reduces forgetting; negative R means forcing old routes worsens forgetting. We use the same F selection as the endpoint report, with interpolation weights carried through to R. Paired document bootstrap jointly resamples D₀ and D₁ and reselects the minimum at each fixed threshold; trained weights, LR choices, and base models remain fixed. Intervals describe conditional document-sampling uncertainty, not the variability of new models.

![Signed replay effect with document bootstrap intervals](../results/router_mechanism/replicated/threshold-bootstrap/matched_replay_conditional.png)

The most important negative result is E8 StarCoderData Muon→AdamW: R = −.1681 (conditional 95% interval [−.2682,−.0602]). The earlier seed-42 snapshot showed helpful replay at the common target, but the full three-base endpoint minima include adverse long states. Its mismatch-induced ΔR is −.2199 [−.3195,−.1137] despite positive ΔF = .2591. WikiText E16 AdamW→AdamW also has negative R = −.0099 [−.0122,−.0076]. E16 StarCoderData AdamW-base replay estimates have conditional intervals spanning zero for both arms. Replay is therefore not universally helpful even at the same learning threshold, and cannot explain the mismatch penalty as a universal positive mediated effect. Dense E1 has exactly zero R by construction. The final report will compare across all cells, including reverse-order replay, base-level signs, temporal associations and route balance/instability.

For conditional minimum-forgetting differences, every StarCoderData mismatch contrast remains positive in the 95% jointly reselected document interval. WikiText E4 Muon-base reversal persists (−.0112 [−.0204,−.0003]); E1 Muon-base near-zero effect is uncertain (+.0039 [−.0163,+.0275]). At the primary targets, the lowest paired support fraction is .9837 for dense AdamW StarCoderData; all other paired contrasts have full support. These are not independent-model significance tests.

[10,000-draw arm results](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_arms.csv) · [paired switch results](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_switches.csv) · [coverage](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_coverage.csv) · [selection counts](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_selection.csv) · [provenance](../results/router_mechanism/replicated/interim_provenance.json).
