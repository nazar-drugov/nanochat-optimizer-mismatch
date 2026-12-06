# Optimizer-mismatch study — report index

**Start here:** [Consolidated scientific evidence](replicated_router_mechanism_evidence.md) · [HTML with figures](replicated_router_mechanism_evidence.html). This is the authoritative synthesis of the three research questions in [the experiment specification](../docs/report.tex). It incorporates the completed three-base replication and saved-data mechanism analyses, with the December 6 presentation updates. Earlier snapshots are retained in [HISTORY.md](HISTORY.md), not silently replaced as scientific records.

**Paper figures and LaTeX tables:** [paper-figures/](paper-figures/README.md).

**Significance, effect sizes and open questions behind the paper's claims:** [claim_statistics.md](claim_statistics.md) ([HTML](claim_statistics.html)).

**How much each expert's weights change, and what that means for route replay:** [expert_weight_change.md](expert_weight_change.md) ([HTML](expert_weight_change.html)).

## Q1. Does optimizer mismatch increase forgetting at a fixed amount of learning?

[Read Q1 in the consolidated report](replicated_router_mechanism_evidence.html#1-learning-forgetting-trade-off) · [Complete replicated endpoints](replicated_endpoint_evidence.md) ([HTML](replicated_endpoint_evidence.html)) · [Within-run minima and conditional replay](replicated_within_run_and_replay.md) ([HTML](replicated_within_run_and_replay.html)).

The full cohort comprises 24 pretrained bases and 1,440 selected-LR fine-tuning endpoints: four expert counts (1, 4, 8, 16), four pretraining-to-fine-tuning optimizer pairs, two datasets, five independently decayed horizons, three base seeds and three FT seeds per base. The endpoint and within-run estimands are distinct; error bars describe variability across the three base-seed means.

| Evidence | Data and figures |
|---|---|
| Raw learning, forgetting, LR and absolute validation losses | [1,440 endpoints](../results/replicated_endpoint_evidence/derived/selected_endpoints.csv) · [160 endpoint summaries](../results/replicated_endpoint_evidence/derived/endpoint_summary.csv) |
| Endpoint trade-off and matched forgetting | [SC curves](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_starcoderdata.png) · [WT curves](../results/replicated_endpoint_evidence/derived/endpoint_tradeoff_wikitext103.png) · [F by sparsity](../results/replicated_endpoint_evidence/derived/matched_forgetting_by_sparsity.png) |
| Final learning and forgetting versus run length | SC [L](../results/replicated_endpoint_evidence/derived/endpoint_learning_vs_steps_starcoderdata.png) / [F](../results/replicated_endpoint_evidence/derived/endpoint_forgetting_vs_steps_starcoderdata.png) · WT [L](../results/replicated_endpoint_evidence/derived/endpoint_learning_vs_steps_wikitext103.png) / [F](../results/replicated_endpoint_evidence/derived/endpoint_forgetting_vs_steps_wikitext103.png) |
| Agreed endpoint thresholds (SC 1.50, WT 0.25) | [F cells](../results/replicated_endpoint_evidence/derived/matched_cells.csv) · [seed-specific minima and brackets](../results/replicated_endpoint_evidence/derived/matched_selections.csv) · [paired differences](../results/replicated_endpoint_evidence/derived/matched_per_seed.csv) · [support](../results/replicated_endpoint_evidence/derived/coverage.csv) |
| Agreed within-run thresholds (SC 1.00, WT 0.12) | [SC minima](../results/router_mechanism/replicated/within-run/within_run_F_starcoderdata.png) · [WT minima](../results/router_mechanism/replicated/within-run/within_run_F_wikitext103.png) · [summary and support](../results/router_mechanism/replicated/within-run/within_run_summary.csv) · [individual minima](../results/router_mechanism/replicated/within-run/within_run_selections.csv) |

## Q2. Does switching optimizers change routes or balance, and are those changes associated with forgetting?

[Read Q2 in the consolidated report](replicated_router_mechanism_evidence.html#2-stability-balance-and-forgetting) · [Model-level stability and balance](replicated_router_model_evidence.md) ([HTML](replicated_router_model_evidence.html)) · [Per-layer, token and expert evidence](replicated_router_token_expert.md) ([HTML](replicated_router_token_expert.html)) · [Conditional document inference](replicated_document_inference.md) ([HTML](replicated_document_inference.html)).

The model-level report defines base displacement, between-checkpoint instability and marginal-load TV. Read results conditional on the selected-LR protocol and distinguish association from causal evidence.

| Evidence | Data and figures |
|---|---|
| Equal-step router diagnostics | [Endpoint-run metrics](../results/router_mechanism/replicated/horizon-diagnostics/run_horizon_metrics.csv) · [means/SDs](../results/router_mechanism/replicated/horizon-diagnostics/horizon_summary.csv) |
| Router metric versus horizon: SC | [Displacement](../results/router_mechanism/replicated/horizon-diagnostics/displacement_vs_horizon_starcoderdata.png) · [Adjacent instability](../results/router_mechanism/replicated/horizon-diagnostics/adjacent_instability_vs_horizon_starcoderdata.png) · [MaxVio](../results/router_mechanism/replicated/horizon-diagnostics/maxvio_vs_horizon_starcoderdata.png) · [Load TV](../results/router_mechanism/replicated/horizon-diagnostics/load_tv_vs_horizon_starcoderdata.png) |
| Router metric versus horizon: WT | [Displacement](../results/router_mechanism/replicated/horizon-diagnostics/displacement_vs_horizon_wikitext103.png) · [Adjacent instability](../results/router_mechanism/replicated/horizon-diagnostics/adjacent_instability_vs_horizon_wikitext103.png) · [MaxVio](../results/router_mechanism/replicated/horizon-diagnostics/maxvio_vs_horizon_wikitext103.png) · [Load TV](../results/router_mechanism/replicated/horizon-diagnostics/load_tv_vs_horizon_wikitext103.png) |
| Router differences at common endpoint learning threshold | [paired effects by E](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_router_contrasts.png) · [paired base differences](../results/router_mechanism/replicated/horizon-diagnostics/paired_base_differences.csv) · [summary contrasts](../results/router_mechanism/replicated/horizon-diagnostics/paired_contrasts.csv) · [Spearman correlations](../results/router_mechanism/replicated/horizon-diagnostics/matched_forgetting_correlations.csv) · [paired-centered categorical correlations](../results/router_mechanism/replicated/horizon-diagnostics/contrast_overview.csv) |
| Temporal and cross-horizon checks | [controlled slopes](../results/router_mechanism/replicated/model/within_run_slopes.csv) · [held-out FT prediction](../results/router_mechanism/replicated/model/heldout_ft_prediction.csv) · [horizon slopes](../results/router_mechanism/replicated/model/horizon_slopes.csv) · [exact adjacent checkpoint data](../results/router_mechanism/replicated/interval-export.csv.gz) |
| Token, expert and layer evidence | [SC terminal profiles](../results/router_mechanism/replicated/token-expert/token_expert_horizons_starcoderdata.png) · [WT terminal profiles](../results/router_mechanism/replicated/token-expert/token_expert_horizons_wikitext103.png) · [terminal summaries](../results/router_mechanism/replicated/token-expert/terminal_token_expert_summary.csv) · [layer correlations](../results/router_mechanism/replicated/layers/matched_layer_correlations.csv) |
| Document-level inference | [weighting comparison](../results/router_mechanism/replicated/documents-model/document_displacement_weighting.png) · [12,672 conditional fixed-effect fits](../results/router_mechanism/replicated/documents-model/document_fixed_effects.csv) · [stratified permutation tests](../results/router_mechanism/replicated/documents-model/document_permutations.csv) |

## Q3. Does restoring pretrained routes causally reverse forgetting, and by how much?

[Read Q3 in the consolidated report](replicated_router_mechanism_evidence.html#3-causal-intervention-replay) · [Replay results and interpretation](replicated_router_mechanism_evidence.md) · [Model-level replay](replicated_router_model_evidence.md) · [Conditional replay trajectories](replicated_document_inference.md).

Replay intervenes on hard route assignments at fixed fine-tuned weights, retaining the current soft gates. The signed decomposition is F = R + W; χ₁ = R/F is not a unique causal mediation fraction.

| Evidence | Data and figures |
|---|---|
| Base-specific χ₁ at headline matched learning | [SC](../results/router_mechanism/replicated/horizon-diagnostics/chi1_matched_learning_starcoderdata.png) · [WT](../results/router_mechanism/replicated/horizon-diagnostics/chi1_matched_learning_wikitext103.png) · [base components and ratios](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_base_means.csv) · [cell summaries](../results/router_mechanism/replicated/horizon-diagnostics/matched_learning_summary.csv) |
| Signed R and W, paired router effects | [verified minima](../results/router_mechanism/replicated/matched-router/verified_matched_router_minima.csv) · [matched cells](../results/router_mechanism/replicated/matched-router/matched_router_cells.csv) · [paired seed blocks](../results/router_mechanism/replicated/matched-router/paired_router_seed_blocks.csv) |
| Conditional resampling and actual endpoint replay | [threshold-bootstrap arm estimates](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_arms.csv) · [paired switch estimates](../results/router_mechanism/replicated/threshold-bootstrap/threshold_bootstrap_switches.csv) · [replay trajectory data](../results/router_mechanism/replicated/documents-model/document_replay_trajectory.csv) · [replay signs by horizon](../results/router_mechanism/replicated/documents-model/replay_by_horizon.png) |

## Methods, pretraining and provenance

- [Complete 24-base pretraining comparison](cross_sparsity_pretraining_replication.md) · [base manifest](../results/cross_sparsity_pretraining_replication/base_manifest.json) · [raw pretraining metrics](../results/cross_sparsity_pretraining_replication/final_pretraining.csv).
- [Experiment specification](../docs/report.tex) · [protocol and approved decisions](../PRETRAINING_PROTOCOL.md) · [handoff/current status](../HANDOFF.md) · [implementation and recovery log](../LOG_CHANGES.md) · [project working norms](../AGENTS.md).
- [Cross-author checkpoint registry](../CHECKPOINTS.md) · [run inventory](../results/checkpoint_registry/runs.csv) · [checkpoint inventory](../results/checkpoint_registry/checkpoints.csv) · [endpoint source hashes](../results/replicated_endpoint_evidence/derived/provenance.json) · [W&B replica provenance](../results/replicated_endpoint_evidence/derived/replica_wandb_provenance.csv).
- [Mechanism selected runs](../results/router_mechanism/replicated/selected_runs.csv) · [seed-42 LR-grid runs](../results/router_mechanism/replicated/grid_runs.csv) · [horizon-diagnostic provenance](../results/router_mechanism/replicated/horizon-diagnostics/provenance.json) · [document provenance](../results/router_mechanism/replicated/documents-model/provenance.json).

## History and scope

[Complete report history](HISTORY.md) lists the original pilot, LR selection, bug correction, launch, replication and mechanism milestones in order. Partial pilot or replication snapshots are superseded for *full-cohort conclusions*, but remain useful for the decisions and run provenance they document. Older retention proposals and the tracker are historical; consult the adopted protocol and handoff for current practice. No original report or artifact path has been removed.
