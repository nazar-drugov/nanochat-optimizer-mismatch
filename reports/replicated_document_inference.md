# Full-cohort conditional document inference and replay trajectories

**December 5, 2026.** Final saved-data analysis job 31816309 completed successfully. All training and all sixteen planned analysis tasks have now completed and been accounted for. The initial document job failed solely on node-local mount device identifiers; all other fields of its 16,416 checkpoint references agreed exactly. The repaired identity guard was independently reviewed and tested (12 tests passed); no scientific input or estimator changed.

## Document-level associations

The analysis uses 1,367 scored D₀ documents (1,047,614 scored tokens), 9,202 sparse physical states and four outcomes (F, R, W, R₀). The conditional regressions remove document and actual checkpoint fixed effects; the incremental and paired switch-minus-match versions use the corresponding physical changes or paired differences. All states use the same document identities. The 10,000 shared document-cluster multiplier draws quantify conditional sampling uncertainty; token weighting targets the scored-token population, whereas equal-document weighting targets an average document. Neither turns documents, checkpoints or tokens into additional independently pretrained models.

Median slope per .1 change in displacement (positive / total design × base cells in parentheses):

| Comparison, weighting | StarCoderData F | WikiText F |
|---|---:|---:|
| Checkpoint level, token | +.3501 (36/36) | +.1633 (35/36) |
| Checkpoint level, equal document | −.1739 (11/36) | +.4268 (20/36) |
| Increment, token | +.1161 (36/36) | +.0235 (35/36) |
| Increment, equal document | +.0023 (19/36) | −.0095 (18/36) |
| Switch minus match, token | +.1259 (18/18) | +.0114 (15/18) |
| Switch minus match, equal document | +.0501 (13/18) | −.1893 (6/18) |

![Document-weighted versus token-weighted displacement slopes](../results/router_mechanism/replicated/documents-model/document_displacement_weighting.png)

The token-weighted association is quite consistent, but it is mostly with W (fixed-hard-route forgetting), not replay recovery R. For all-horizon checkpoint levels the median R slopes are +.0271 SC and +.0149 WT, versus W +.3127 and +.1480. The medians need not add exactly although the decomposition holds for every fit. Equal-document weighting reverses the median level association in SC; WT's switch comparison also reverses. These are substantive weighting-sensitive results, not a universal mechanism.

The original-horizon endpoint permutation tests synchronize whole document profiles within strata of base loss and length across three FT seeds. Median within-state rank association across 36 sparse base-cells is .0441 SC (22/36 positive) and .1827 WT (31/36 positive). The existing seed42 Holm family retains 10/12 SC and 11/12 WT conditional F tests at .05, including some negative associations. The other bases are descriptive replication, not additional family-adjusted confirmatory tests.

## Expert exposure and actual adjacent changes

Positive token-weighted F slopes, all horizons (levels and increments contain 36 cells/corpus; paired switch comparison 18):

| Predictor | SC levels | SC increments | WT levels | WT increments | SC switch | WT switch |
|---|---:|---:|---:|---:|---:|---:|
| Leave-one-document-out overload | 30/36 | 25/36 | 19/36 | 9/36 | 11/18 | 3/18 |
| Base-route-weighted expert weight movement | 17/36 | 14/36 | 30/36 | 30/36 | 11/18 | 12/18 |
| Cumulative FT load exposure on base routes | 25/36 | 5/36 | 10/36 | 2/36 | 4/18 | 2/18 |
| Actual adjacent flips | — | 33/36 | — | 18/36 | — | — |

The held-out document exposure predictors provide conditional correlational evidence, not an independent expert manipulation. WT expert movement associations are more consistent than SC, whereas cumulative training exposure has predominantly negative incremental slopes. As with the model-level temporal fits, adjacent flip effects are much clearer on SC than WT. This is compatible with common weight or representation changes, not proof that route movement causes the underlying forgetting.

## Causal replay at actual endpoints

The following are counts out of 36 sparse optimizer × E × base cells per dataset/horizon; each cell averages the three FT seeds, with paired 10,000-draw document bootstrap intervals conditional on those fitted models. These are pointwise intervals, not multiplicity-adjusted or independent-model significance claims.

| Dataset | Horizon | Helpful R (95% interval >0) | Adverse R (95% interval <0) | Includes zero |
|---|---:|---:|---:|---:|
| SC | 60 | 35 | 0 | 1 |
| SC | 240 | 35 | 1 | 0 |
| SC | 960 | 31 | 4 | 1 |
| SC | 1,920 | 27 | 8 | 1 |
| SC | 3,200 | 13 | 23 | 0 |
| WT | 60 | 35 | 1 | 0 |
| WT | 240 | 34 | 2 | 0 |
| WT | 720 | 34 | 2 | 0 |
| WT | 1,920 | 34 | 2 | 0 |
| WT | 3,200 | 33 | 2 | 1 |

![Conditional replay sign by horizon](../results/router_mechanism/replicated/documents-model/replay_by_horizon.png)

This is a particularly clear negative finding: replay becomes adverse on long StarCoderData runs (23/36 cells at 3,200), whereas on WikiText it is typically helpful throughout. At the actual E8 StarCoderData Muon-base 3,200-step endpoints, switched-minus-matched R is −.7385, −1.5321, −.0780 for bases 42,43,44, while the reverse-order contrasts R₀ are +.8493,+.8253,+.3244. All six conditional intervals exclude zero. The total forgetting gaps are only −.0017,+.0349,−.0045, respectively: weight-route interactions can be large even when overall forgetting differences are small. At matched endpoint learning, adverse E8 SC M→A mean R is driven mainly by one base; the 3,200 same-step contrast is a different comparison. Replay is causal for the specific hard-route intervention at fixed weights; it does not establish that training-time route stabilization would reverse forgetting or that R is a unique causal mediation share.

## Verification and evidence

- [12,672 fixed-effect fits](../results/router_mechanism/replicated/documents-model/document_fixed_effects.csv) and [288 permutation rows](../results/router_mechanism/replicated/documents-model/document_permutations.csv).
- [294,464 within-state association rows](../results/router_mechanism/replicated/documents-model/document_state_associations.csv), [92,020 displacement-bin rows](../results/router_mechanism/replicated/documents-model/document_displacement_bins.csv), [8,208 replay trajectory/contrast rows](../results/router_mechanism/replicated/documents-model/document_replay_trajectory.csv).
- All five downloaded tables match remote SHA-256 hashes. Every sparse physical state has the expected association and bin coverage; per-state bins sum to the exact document/token counts. Every F/R/W fitted slope obeys decomposition (maximum residual <5e−13); every replay trajectory mean agrees with independently recomputed state scalar or paired contrast (maximum error <4e−15).
- [Final consolidated report](replicated_router_mechanism_evidence.md), [provenance](../results/router_mechanism/replicated/documents-model/provenance.json).
