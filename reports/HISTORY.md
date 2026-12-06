# Scientific report history

[Current report index](README.md) · [Authoritative consolidated evidence](replicated_router_mechanism_evidence.md) · [HTML](replicated_router_mechanism_evidence.html).

This chronology preserves the original files at their existing paths. “Historical” means a record of what was known or agreed at that milestone; “superseded” means a later complete-cohort report should be used for current scientific conclusions. The November 26 exported Claude artifacts retain their source links in the original reports. Nothing here changes the underlying datasets or invalidates valid historical observations.

## November 24–27 — original E8 pilots and corrected evidence

- **Nov 24–26:** [Implementation tracker](tracker.md) — historical planning snapshot ([original artifact](https://claude.ai/artifact/4tbXf1M5nneqzSYW4NEJYo)); superseded for current status.
- **Nov 25:** [E8 pretraining summary](pretraining_summary.md) — original LR sweep, transfer check and six-base recipe ([original artifact](https://claude.ai/artifact/TP3GZWWwJHK2EqVu3GHdyk)); superseded for cross-sparsity conclusions.
- **Nov 25–26:** [Fine-tuning pilot report](finetune_pilot_report.md) — seed-42 LR selection, corrected design and observations ([original artifact](https://claude.ai/artifact/2uN17JfULvGvtcTFzYUgKx)); superseded for final grids.
- **Nov 26:** [Replay bug impact](finetune_replay_bug_impact.md) — historical diagnostic comparison; affected older measurements were invalid and must not be pooled with corrected results.
- **Nov 27:** [StarCoderData long-main replication](starcoderdata_long_main_report.md) — five selected horizons replicated at E8.
- **Nov 27:** [Learning–forgetting endpoints](finetuning_mismatch_endpoints.md) — E8 curves with replicated SC and provisional long WT pilot; superseded by full replication.
- **Nov 27:** [Raw validation trajectories](finetune_validation_trajectories.md) — eight E8 D0/D1 NLL figures with step-zero baselines; useful historical saved-trajectory detail.
- **Nov 27:** [Matched-learning analysis](matched_learning_analysis.md) — original E8 endpoint and within-run estimands and targets; later full-cohort tables supersede numbers.

## November 27–29 — sparsity extension, LR sweeps and pilot grids

- **Nov 27:** [Sparsity extension plan](sparsity_extension_plan.md) — initial E1 dense-control and E4/E16 design.
- **Nov 27:** [Checkpoint retention plan](finetune_checkpoint_storage_plan.md) — quota/retention trade-offs. Historical proposal, not present-day storage policy.
- **Nov 27:** [Rich router capture](finetune_rich_router_capture.md) — compact all-token summaries, sampled logits and scored-mask tests.
- **Nov 27:** [Sparsity launch report](sparsity_launch_report.md) — pinned implementation, initial Slurm launch and gates; completed later.
- **Nov 27:** [E1 LR sweep](sparsity_e1_pretraining_lr_sweep.md) and [E4 LR sweep](sparsity_e4_pretraining_lr_sweep.md) — independently selected 0.5B rates and 3B transfer checks.
- **Nov 27:** [Pretraining progress](sparsity_pretraining_progress.md) — validation and transfer snapshot.
- **Nov 28:** [Pretraining and FT launch](sparsity_pretraining_and_ft_launch.md) — E1/E4 seed-42 bases and early fine-tuning.
- **Nov 28:** [E1 initial FT grid](sparsity_e1_initial_finetune_grid.md) — provisional edge selection, superseded by final LR choices.
- **Nov 28:** [Nazar's independent E8 pilot](nazar_e8_sparsity_pilot.md) — distinct source and incomplete transfer trials, not part of the canonical replicated endpoint grid.
- **Nov 28:** [E16 handoff](sparsity_e16_handoff.md) — cross-author allocation and source provenance.
- **Nov 28:** [E4 initial FT grid](sparsity_e4_initial_finetune_grid.md) — provisional edge selection.
- **Nov 28:** [E1 completed FT pilot](sparsity_e1_finetune_pilot_complete.md) and [E4 completed FT pilot](sparsity_e4_finetune_pilot_complete.md) — corrected/bracketed short-horizon LRs.
- **Nov 28:** [E16 pretraining LR selection](sparsity_e16_pretrain_lr_selected.md) — final transfer selection.
- **Nov 29:** [E16 initial FT grid](sparsity_e16_initial_finetune_grid.md) and [completed FT pilot](sparsity_e16_finetune_pilot_complete.md) — provisional then final short-horizon selections.
- **Nov 29:** [Seed-42 cross-sparsity pretraining completed](sparsity_pretraining_complete.md) — selected bases; superseded by 24-base replication.
- **Nov 29:** [Cross-sparsity matched learning and routing](cross_sparsity_matched_learning_and_routing.md) — retrospective seed-42 pilot comparisons; now superseded for all-base estimates.
- **Nov 29:** [Router mechanism analysis plan](router_mechanism_analysis_plan.md) — approved analysis choices and proposed interventions.
- **Nov 29:** [Initial mechanism evidence](router_mechanism_evidence.md) ([HTML](router_mechanism_evidence.html)) — partial captured-state cohort, superseded by the full replicated analysis.

## November 29–December 2 — long pilots and endpoint snapshots

- **Nov 29:** [Long-horizon and replication plan](sparsity_horizon_replication_plan.md) — approved staged design, LR selection and retention decisions.
- **Nov 29:** [Long-pilot canary repeats](sparsity_long_canary_repeat_check.md) — same short-control identity and checked numerical variation; provenance retained.
- **Nov 30:** [E1/E4 StarCoderData long pilots](sparsity_long_starcoderdata_e1_e4.md) — five horizons and LR selections.
- **Nov 30:** [576-endpoint snapshot](endpoint_tradeoff_evidence.md) ([HTML](endpoint_tradeoff_evidence.html)) — as-available cross-E trade-offs; superseded.
- **Dec 1:** [E4 WikiText long pilot](sparsity_long_wikitext_e4.md) and [E1 WikiText long pilot](sparsity_long_wikitext_e1.md) — bracketed LRs and learning turnover.
- **Dec 1:** [E16 StarCoderData long pilot](sparsity_long_starcoderdata_e16.md) — completed seed-42 selections.
- **Dec 1:** [648-endpoint snapshot](endpoint_tradeoff_evidence_20261201.md) ([HTML](endpoint_tradeoff_evidence_20261201.html)) — expanded pilot coverage; superseded.
- **Dec 2:** [E16 WikiText long pilot](sparsity_long_wikitext_e16.md) — completed long LR choices.
- **Dec 2:** [672-endpoint snapshot](endpoint_tradeoff_evidence_20261202.md) ([HTML](endpoint_tradeoff_evidence_20261202.html)) — all seed-42 five-horizon pilot endpoints plus existing E8 replication; immutable precursor to the final endpoint export.

## December 2–4 — complete pretrained and fine-tuned seed replication

- **Dec 2:** [E1 six-base audit](sparsity_pretraining_replication_e1.md) — pinned dense-control sources and W&B histories.
- **Dec 3:** [E4 six-base audit](sparsity_pretraining_replication_e4.md), [E16 six-base audit](sparsity_pretraining_replication_e16.md) — actual pinned sources and W&B histories.
- **Dec 3:** [24-base pretraining comparison](cross_sparsity_pretraining_replication.md) — complete, current pretraining evidence.
- **Dec 3:** [E8 fully replicated endpoints](sparsity_finetuning_replication_e8.md) ([HTML](sparsity_finetuning_replication_e8.html)).
- **Dec 3:** [E1 StarCoderData](sparsity_finetuning_replication_e1_starcoderdata.md) ([HTML](sparsity_finetuning_replication_e1_starcoderdata.html)) and [E4 StarCoderData](sparsity_finetuning_replication_e4_starcoderdata.md) ([HTML](sparsity_finetuning_replication_e4_starcoderdata.html)) — intermediate replication milestones.
- **Dec 3:** [E16 StarCoderData](sparsity_finetuning_replication_e16_starcoderdata.md) ([HTML](sparsity_finetuning_replication_e16_starcoderdata.html)) — all 720 SC endpoints now replicated.
- **Dec 4:** [Nazar E16 WT seed-44 wave](sparsity_finetuning_replication_e16_wikitext_nazar.md) ([HTML](sparsity_finetuning_replication_e16_wikitext_nazar.html)) — independent cross-account handoff, complete 60 branches.
- **Dec 4:** [E16 WikiText joint audit](sparsity_finetuning_replication_e16_wikitext.md) ([HTML](sparsity_finetuning_replication_e16_wikitext.html)) — full E16 and E8 cohorts.
- **Dec 4:** [Complete 1,440-endpoint evidence](replicated_endpoint_evidence.md) ([HTML](replicated_endpoint_evidence.html)) — current full-cohort learning–forgetting evidence; supersedes partial replication estimates.

## December 4–6 — full-cohort mechanistic analysis and final consolidation

- **Dec 4:** [Within-run minima and replay](replicated_within_run_and_replay.md) ([HTML](replicated_within_run_and_replay.html)) — current within-run estimands and paired document-bootstrap replay.
- **Dec 4:** [Per-layer, token and expert results](replicated_router_token_expert.md) ([HTML](replicated_router_token_expert.html)) — current route reductions and matched-F associations.
- **Dec 4:** [Model-level stability, balance and replay](replicated_router_model_evidence.md) ([HTML](replicated_router_model_evidence.html)) — current controlled temporal/horizon analysis and replay; includes later formal definitions.
- **Dec 5:** [Full conditional document inference](replicated_document_inference.md) ([HTML](replicated_document_inference.html)) — current conditional weighting, permutation and trajectory replay results; final computation recovery complete.
- **Dec 5–6:** [Consolidated three-question report](replicated_router_mechanism_evidence.md) ([HTML](replicated_router_mechanism_evidence.html)) — authoritative synthesis with complete verified evidence, updated optimizer plot convention, equal-step/common-threshold router contrasts and signed χ₁.

For live operational status and decisions, use [HANDOFF.md](../HANDOFF.md), [PRETRAINING_PROTOCOL.md](../PRETRAINING_PROTOCOL.md), [LOG_CHANGES.md](../LOG_CHANGES.md) and the [global checkpoint registry](../CHECKPOINTS.md).
