# Reports

Markdown copies of the study's Claude artifacts, so they live with the code. The online originals may be
newer; these are snapshots taken 2026-11-26 (each file's header names its source and revision).

| File | Source | Content | State |
|---|---|---|---|
| `pretraining_summary.md` | https://claude.ai/artifact/TP3GZWWwJHK2EqVu3GHdyk | E=8 pretraining recipe, 0.5B LR sweep, 3B transfer check, the six base models | Current |
| `finetune_pilot_report.md` | https://claude.ai/artifact/2uN17JfULvGvtcTFzYUgKx | Seed-42 fine-tuning pilots (StarCoderData, WikiText): design, decisions, LR selections, observations | Current to 2026-11-26 06:30; main grids and long pilot finished later (see `HANDOFF.md` §6) |
| `finetuning_mismatch_endpoints.md` | Local report | Learning–forgetting endpoint curves with seed SDs, raw results, and long-pilot status | Complete; StarCoderData all horizons replicated, WikiText long pilot only |
| `finetune_validation_trajectories.md` | Local report | Eight D0/D1 raw validation NLL trajectory figures, baseline and endpoint tables, selected LRs and seed SDs | Complete; all five horizons per dataset |
| `sparsity_long_canary_repeat_check.md` | Local report | Exact repeated short-control identity, numerical differences, recovery | E1/E4 canary results verified |
| `sparsity_horizon_replication_plan.md` | Local report | Approved two-stage long-pilot and pretrained-seed replication plan, storage and checkpoints | Approved 2026-11-29 |
| `sparsity_long_starcoderdata_e1_e4.md` | Local report | Completed E1/E4 StarCoderData long LR grids, endpoint F(1.50), adverse replay and repeated controls | Verified 480 branches; seed-42 pilot |
| `router_mechanism_analysis_plan.md` | Local report | Proposed document-level and temporal mechanism analysis, paired optimizer contrasts, causal replay and controlled load/assignment interventions | Approved; saved-data analysis underway |
| `sparsity_long_starcoderdata_e16.md` | Local report | E16 SC long LR selections, fixed-learning and base-optimizer-specific adverse replay | Complete; 225/225 W&B verified |
| `sparsity_long_wikitext_e1.md` | Local report | Dense WikiText five horizons, bracketed LRs, learning turnover, fixed-learning and replay | Complete; 285/285 W&B verified |
| `sparsity_long_wikitext_e4.md` | Local report | E4 WikiText five horizons, bracketed LRs, learning turnover, fixed-learning and replay | Complete; 285/285 W&B verified |
| `sparsity_long_wikitext_e16.md` | Local report | Final E16 WT long LR choices, backward learning, matched F and positive replay | Complete; 315/315 W&B verified |
| `cross_sparsity_pretraining_replication.md` | Local report | Complete 24-base comparison, val/D0 means and paired optimizer advantages, selected LRs | Complete; all 24 bases audited and 12 new W&B histories verified |
| `sparsity_pretraining_replication_e4.md` | Local report | E4 six pinned bases, val/D0 with seed spread, pool-backed new sources | Complete; four new W&B histories verified |
| `sparsity_pretraining_replication_e16.md` | Local report | E16 six pinned bases, original Nazar pins, new pool-backed sources | Complete; four new W&B histories verified |
| `sparsity_pretraining_replication_e1.md` | Local report | E1 six pinned bases, three seeds per optimizer, validation/D0 and seed spread | Complete; new four full W&B histories verified |
| `sparsity_finetuning_replication_e16_wikitext.md` / HTML | Local report | E16 all 360 endpoints, WikiText E8/E16 F 2×2 and five-horizon curves | Dec. 4; 120 new joint WT endpoints fully verified |
| `sparsity_finetuning_replication_e16_wikitext_nazar.md` / HTML | Local report | Cross-account E16 WikiText seed44 handoff, exact data/pin and W&B/registry verification | Dec. 4; all 60/60 branches, 13/13 GPU jobs verified |
| `sparsity_finetuning_replication_e16_starcoderdata.md` / `sparsity_finetuning_replication_e16_starcoderdata.html` | Local report | Fully replicated all-E StarCoderData tradeoffs, F 2×2 cells and scaling | Dec. 3; all 720 SC selected endpoints, W&B verified E16 120 replicas |
| `sparsity_finetuning_replication_e4_starcoderdata.md` / `sparsity_finetuning_replication_e4_starcoderdata.html` | Local report | E1/E4/E8 three-base StarCoderData tradeoffs and F 2×2 cells | Dec. 3; all 120 new E4 StarCoderData endpoints W&B verified |
| `sparsity_finetuning_replication_e1_starcoderdata.md` / `sparsity_finetuning_replication_e1_starcoderdata.html` | Local report | Dense control vs E8 three-base StarCoderData tradeoff and F 2×2 cells | Dec. 3; all 120 new E1 StarCoderData endpoints W&B verified |
| `sparsity_finetuning_replication_e8.md` / `sparsity_finetuning_replication_e8.html` | Local report | Complete E8 both-dataset five-horizon endpoint replication, F 2×2 and raw losses | Dec. 3; 360 E8 endpoints, all 48 new W&B histories verified |
| `endpoint_tradeoff_evidence_20261202.md` / `endpoint_tradeoff_evidence_20261202.html` | Local report | Complete five-horizon seed-42 endpoint cross-E evidence, ten 2×2 tables, layer metrics and replay | Dec. 2 snapshot; 672 selected endpoints, pretrained-seed replication queued |
| `endpoint_tradeoff_evidence_20261201.md` / `endpoint_tradeoff_evidence_20261201.html` | Local report | Updated endpoint-only cross-E trade-offs, ten 2×2 tables, layer metrics and signed replay | Dec. 1 snapshot; 648 selected endpoints, only E16 WikiText long unfinished |
| `endpoint_tradeoff_evidence.md` / `endpoint_tradeoff_evidence.html` | Local report | Endpoint-only cross-E trade-offs, ten matched-learning 2×2 tables, log scaling, layer diagnostics and signed replay | Nov. 30 snapshot; 576 selected endpoints, unfinished LR sweeps excluded |
| `router_mechanism_evidence.md` / `router_mechanism_evidence.html` | Local report | Three research questions, 2×2 forgetting, time and horizon associations, and replay evidence | Complete for the captured-state cohort |
| `cross_sparsity_matched_learning_and_routing.md` | Local report | Common endpoint targets, cross-E 2×2 F, log2 fits, threshold robustness, router correlations and conditional replay intervals | Complete on seed-42 pilot cohort |
| `matched_learning_analysis.md` | Local report | Headline 2×2 minimum-forgetting F at endpoint and within-run learning thresholds, paired contrasts, seed SDs and sensitivity | Complete for E=8; document bootstrap and replay analysis remain open |
| `sparsity_extension_plan.md` | Local report | E=1 dense control and E=4/16 extension design, LR tuning, implementation blockers, compute estimates, decisions | Initial seed-42, three-horizon plan approved; see launch report |
| `finetune_checkpoint_storage_plan.md` | Local report | Actual ORCD quota and measured checkpoint sizes, hard-link deduplication, retention scope and registry | Storage decision needed for full state retention |
| `finetune_rich_router_capture.md` | Local report | Approved compact all-token router summaries, raw sampled logits, correct scored flip attribution, tests and GPU canary | Implemented and deployed; GPU canaries pending |
| `sparsity_launch_report.md` | Local report | Reviewed implementation, pinned cluster checkout, E=1/4/16 launch IDs, workflow ledgers and pending gates | Submitted 2026-11-27; awaiting Slurm scheduling |
| `sparsity_e1_pretraining_lr_sweep.md` | Local report | Dense E1 seed-42 0.5B independent LR selection and transfer jobs | Complete; 3B checks queued |
| `sparsity_e4_pretraining_lr_sweep.md` | Local report | E4 seed-42 0.5B independent LR selection and transfer jobs | Complete; 3B checks queued |
| `sparsity_e16_finetune_pilot_complete.md` | Local report | Final E16 LR choices and 72 selected endpoints | Complete; 414/414 W&B verified |
| `sparsity_e16_initial_finetune_grid.md` | Local report | E16 initial 360 branches and LR bracketing | Complete; see final report |
| `sparsity_pretraining_complete.md` | Local report | Final selected seed-42 base losses and LRs across all four sparsities, figure, W&B verification | All bases and selected-LR pilots complete |
| `sparsity_e16_pretrain_lr_selected.md` | Local report | E16 final full-budget LR choices and comparison to E1/E4/E8 | Complete; see final-base report |
| `sparsity_e16_handoff.md` | Local report | E16 transfer to Nazar and evidence reuse | Handoff confirmed, coordinator running and remaining GPU trials queued |
| `nazar_e8_sparsity_pilot.md` | Local report | Independent E8 pilot purpose, LR comparison, provenance and offline W&B | Short sweep complete; 2/6 3B trials complete, remainder cancelled |
| `sparsity_e4_finetune_pilot_complete.md` | Local report | Final E4 LR selections and 72 selected endpoints | Complete; 414/414 W&B |
| `sparsity_e4_initial_finetune_grid.md` | Local report | E4 initial FT grid and provisional LR selections | 360/360 synced; 36 extension branches submitted |
| `sparsity_e1_finetune_pilot_complete.md` | Local report | Final dense-control LR picks, 72 selected endpoints, and replay identity check | Complete; 405/405 W&B |
| `sparsity_e1_initial_finetune_grid.md` | Local report | Dense initial FT grid, provisional LR winners and first edge extension | 360/360, WikiText bracketed; SC extensions queued |
| `sparsity_pretraining_and_ft_launch.md` | Local report | Final E1/E4 seed-42 bases, E16 sweep, and initial FT progress | Snapshot 2026-11-28 09:20 Eastern |
| `sparsity_pretraining_progress.md` | Local report | Cross-E validation losses, perplexities, LR fits and initial 3B transfer checks | Snapshot 2026-11-27 23:19 EST |
| `finetune_replay_bug_impact.md` | Local report | Fixed-LR paired before/after comparison of the replay bug relative to seed spread | Complete |
| `starcoderdata_long_main_report.md` | Local report | Replicated StarCoderData long horizons, checks and endpoint interpretation | Complete |
| `tracker.md` | https://claude.ai/artifact/4tbXf1M5nneqzSYW4NEJYo | Implementation tracker: stages, plan, implemented items, action items | Stale since 2026-11-24 (kept for its resolved decisions) |

Charts are PNGs written by the repo's generators into their own output folders and linked from here, not
stored in `reports/`: `scripts/plot_finetune_pilot.py` → `results/e8/figures/` (rerun it after a summary JSON
changes). The online docs' interactive charts are not exported.

For the current state of the study, read `HANDOFF.md` and `LOG_CHANGES.md`. If an online report is
updated, re-export it here.

- [Complete three-base learning–forgetting endpoint evidence](replicated_endpoint_evidence.md)
  ([HTML](replicated_endpoint_evidence.html), Dec 4): all 1,440 selected endpoints,
  four sparsities, two datasets, full replication, headline F 2×2 tables at fixed
  learning, seed-level contrasts, and raw endpoint losses. Supersedes partial
  sparsity-specific endpoint snapshots for final matched-learning comparisons.
- [Complete-cohort within-run F and conditional replay milestone](replicated_within_run_and_replay.md)
  ([HTML](replicated_within_run_and_replay.html), Dec 4): agreed lower within-run
  targets, 1,404 supported minima, and joint D0/D1 document-bootstrap replay results.
- [Replicated per-layer, token and expert route evidence](replicated_router_token_expert.md)
  ([HTML](replicated_router_token_expert.html), Dec 4): ten-layer matched-F scatter,
  12,960 layer selections, exact adjacent token/expert diagnostics and coverage.
- [Replicated model-level stability, balance and replay](replicated_router_model_evidence.md)
  ([HTML](replicated_router_model_evidence.html), Dec 4): full matched router
  correlations and paired effects; controlled temporal/horizon slopes and
  held-out FT-stream prediction; signed replay with base-level heterogeneity.
- [Consolidated full-cohort scientific evidence](replicated_router_mechanism_evidence.md)
  ([HTML](replicated_router_mechanism_evidence.html), Dec 5): final consolidated report answering the three questions with complete verified
  endpoint, router, model, matched-replay and conditional document evidence.
  All sixteen scientific analysis tasks accounted for.

- [Full-cohort conditional document inference](replicated_document_inference.md)
  ([HTML](replicated_document_inference.html), Dec 5): weighting-sensitive
  conditional slopes, stratified permutations, replay trajectories across all
  horizons, and verified completion of the final analysis task.
