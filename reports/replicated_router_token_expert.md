# Replicated per-layer, token and expert route evidence

**December 4, 2026.** The eight saved-data routing shards and merge completed successfully (12,203 distinct physical checkpoints). This report covers the paper's per-layer instability/MaxVio scatter, exact hard-token transitions and per-expert diagnostics, complementing the [complete endpoint](replicated_endpoint_evidence.md) and [within-run/replay](replicated_within_run_and_replay.md) reports. Model-level interval regressions and document-level conditional effects are still queued.

## Coverage and what is measured

All 12,203 physical states have D₀ hard routes; 9,452 have D₁ hard routes and deterministic soft samples. The 2,751 historical E8 states lack exact saved D₁ hard routes and rich soft samples, although some scalar summaries exist. Of 1,440 selected final endpoints, all D₀ routes and 1,128 D₁ routes are present. All missing metrics are explicitly marked; incomplete base blocks do not contribute an apparently fully replicated estimate. E1 is a routing-free control, excluded from sparse correlations. Tokens are the scored prefix positions, not independent training experiments; losses are per document, not separately per token.

**Instability relative to base** is hard expert displacement per layer. Adjacent instability compares successive measured states; persistent displaced routes need not flip again. MaxVio = E × max expert load − 1. Load TV measures redistribution of marginal loads. Macro retention averages the fraction of an expert's original tokens that it still receives, across experts and layers. Multi-layer displacement counts tokens whose expert changes in at least two layers; co-flips measure cross-layer joint changes. FT load CV refers to cumulative fine-tuning assignments. Reassignment and balanced marginal loads can coexist.

## Paper-defined matched-learning per-layer evidence

The exact independently verified F-minimum brackets are reused for routing metrics; interpolated metrics are descriptions of a segment, not a physically realized router. Endpoint target SC1.50/WT.25, within-run target SC1.00/WT.12. The 12,960 sparse layer selections consist of 2,160 endpoint and 10,800 within-run values (ten layers); 1,440 cells and 1,680 correlations. For each layer and base-seed block, the Spearman correlation uses three FT-seed means across 12 sparse optimizer × architecture cells, or six paired switch-minus-match differences. We report mean ± SD over the three base-specific correlations; layers and conditions are descriptive comparisons, not independent replicas.

![StarCoderData displacement vs F](../results/router_mechanism/replicated/layers/layer_scatter_displacement_fraction_starcoderdata.png)
![StarCoderData MaxVio vs F](../results/router_mechanism/replicated/layers/layer_scatter_maxvio_starcoderdata.png)
![WikiText displacement vs F](../results/router_mechanism/replicated/layers/layer_scatter_displacement_fraction_wikitext103.png)
![WikiText MaxVio vs F](../results/router_mechanism/replicated/layers/layer_scatter_maxvio_wikitext103.png)
![Layer-specific correlations](../results/router_mechanism/replicated/layers/layer_spearman.png)

Median across the ten layer-specific mean correlations (range in parentheses):

| D₀ metric | SC F | SC paired ΔF | WT F | WT paired ΔF |
|---|---:|---:|---:|---:|
| Base displacement | .268 (.051,.557) | .429 (.086,.905) | .441 (−.138,.536) | .543 (.371,.619) |
| MaxVio | .161 (.026,.254) | .010 (−.390,.371) | .177 (−.023,.308) | .352 (.238,.543) |
| Load TV to base | .256 (.028,.359) | .057 (−.257,.410) | .241 (−.028,.368) | .276 (.010,.448) |
| Displacement / chance flip | .281 (.077,.627) | .438 (.124,.943) | .476 (−.184,.599) | .543 (.257,.676) |

Displacement is more consistently associated with forgetting than load imbalance, especially for paired mismatch effects on StarCoderData. WikiText shows some balance association too, with heterogeneous layers. Chance normalization divides by the independent-marginal expected flip probability and can exceed one; excess displacement is measured displacement beyond the minimum marginal-TV bound. These are not evidence that changing routes necessarily causes the observed forgetting.

## Additional per-token and per-expert matched-F correlations

Mean Spearman ± SD across the three base blocks (absolute F over 12 sparse cells, switch ΔF over six paired contrasts):

| D₀ metric | SC F | SC ΔF | WT F | WT ΔF |
|---|---:|---:|---:|---:|
| Displaced in ≥2 layers | .492 ± .081 | .924 ± .033 | .382 ± .280 | .638 ± .087 |
| Macro expert retention | −.531 ± .143 | −.848 ± .087 | −.380 ± .269 | −.657 ± .099 |
| Cumulative FT load CV | −.317 ± .087 | .086 ± .206 | −.040 ± .099 | −.238 ± .165 |
| Expert update norm, base-weighted | .091 ± .183 | .067 ± .087 | .350 ± .128 | .714 ± .000 |

The strongest replicated associations are with multi-layer token displacement and per-expert retention, not aggregate training-load CV. The four multi-layer associations are positive in all three base blocks; macro-retention associations are negative in all three. With n=3 the minimum two-sided sign-test p is .25. The apparently perfect agreement of WikiText ΔF vs update exposure at .714 is the same rank correlation on six cells, not three independently precise causal estimates. All seven metrics, including co-flips, exposure gap and FT-versus-base load TV, are in the data tables.

## Exact terminal intervals at equal training horizon

All finite metrics use three base means and three FT seeds per base. Here the four optimizer-pair means are averaged equally; the terminal interval spans the last 96 steps for SC960 and 72 for WT720. The terminal any-layer indicators are fractions of scored tokens, not mean per-layer flip probabilities or rates per step.

| Dataset | E | Base-displaced ≥2 layers | Any terminal flip | Any terminal return to base | Expert macro retention | Cumulative FT load CV |
|---|---:|---:|---:|---:|---:|---:|
| SC | 4 | 89.5% | 72.4% | 38.6% | 66.7% | .0754 |
| SC | 8 | 92.4% | 69.4% | 32.0% | 63.9% | .1181 |
| SC | 16 | 97.9% | 80.6% | 31.7% | 55.3% | .1768 |
| WT | 4 | 59.0% | 54.2% | 28.1% | 81.2% | .0461 |
| WT | 8 | 68.2% | 55.6% | 26.3% | 78.2% | .0829 |
| WT | 16 | 83.9% | 63.9% | 25.3% | 71.2% | .1264 |

At the middle-long SC960 endpoint, mismatch increases multi-layer displacement and adjacent any-layer flips in 12/18 paired base means, while it increases forgetting in only 9/18 same-step base means. At WT720 all 18 base means show more displacement and terminal flips, but only 14/18 show more forgetting. Across five horizons, Muon FT has lower cumulative training load CV than AdamW FT in 258/270 SC and 190/270 WT within-base/FT-seed paired comparisons. This is optimizer-dependent rather than a universal mismatch effect. Equal-step comparisons need not be equal-learning, and some shared prefixes mean the counted pairs are not independent significance tests.

![StarCoderData terminal token/expert course](../results/router_mechanism/replicated/token-expert/token_expert_horizons_starcoderdata.png)
![WikiText terminal token/expert course](../results/router_mechanism/replicated/token-expert/token_expert_horizons_wikitext103.png)

## Supporting evidence and reproducibility

- [All per-layer seed minimum values](../results/router_mechanism/replicated/layers/matched_layers.csv), [cell summaries](../results/router_mechanism/replicated/layers/matched_layer_cells.csv), [all endpoint and within-run layer correlations](../results/router_mechanism/replicated/layers/matched_layer_correlations.csv).
- [All matched token/expert values](../results/router_mechanism/replicated/token-expert/matched_token_expert_runs.csv), [cell summaries](../results/router_mechanism/replicated/token-expert/matched_token_expert_cells.csv), [correlations](../results/router_mechanism/replicated/token-expert/matched_token_expert_correlations.csv), [terminal seed records](../results/router_mechanism/replicated/token-expert/terminal_token_expert_runs.csv), [terminal summaries](../results/router_mechanism/replicated/token-expert/terminal_token_expert_summary.csv).
- [Input hashes, cluster paths and coverage](../results/router_mechanism/replicated/token_expert_provenance.json). Raw per-expert transitions, hard-token histograms, and per-layer per-state arrays remain at `/home/hgo/jobs/router-mechanism-replicated-20261204/combined/` (`router_experts.csv.gz`, `route_token_histograms.csv.gz`, `route_layers.csv.gz`, `route_interval_layers.csv.gz`). No new training was required.
- [Layer analysis implementation](../scripts/replicated_router_layers.py), [token/expert summary implementation](../scripts/replicated_token_expert_summary.py). 10 tests passed, and a separate reviewer reproduced all 90,720 matched layer values, 1,680 correlations, 320 terminal summaries and 28 token/expert correlations to numerical precision.
