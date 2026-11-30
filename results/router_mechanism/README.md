# Router mechanism evidence

Read the [evidence report](../../reports/router_mechanism_evidence.md)
([HTML](../../reports/router_mechanism_evidence.html)) for the three scientific
questions, figures, and interpretation. See the
[approved methods](../../reports/router_mechanism_analysis_plan.md) for
estimands and the limits of each significance test.

## What is archived here

| Folder / manifest | Evidence |
|---|---|
| [selected_runs.csv](current/selected_runs.csv) | 528 completed selected-LR fine-tuning runs, with exact source checkpoint, seed, optimizer, LR and endpoint identity |
| [grid_runs.csv](current/grid_runs.csv) | 1,923 clean seed-42 endpoints over the full LR grids |
| [full_scalar/](current/full_scalar) | Temporal, horizon, optimizer-pair and seed-block summaries from the complete extraction |
| [documents/](current/documents) | Stratified document permutations, document × checkpoint fixed effects, and signed paired replay contrasts at actual measured states |
| [threshold_bootstrap/](current/threshold_bootstrap) | Independent D₀ and D₁ document resampling with fixed LRs and, as a sensitivity, reselected minimum-forgetting brackets |
| [adjacent/interval_measurements.csv.gz](current/adjacent/interval_measurements.csv.gz) | Full per-branch/per-split adjacent interval measurements with explicit physical ID, availability, token-layer and any-layer fractions |
| [token_expert/](current/token_expert) | Exact hard-route transitions and expert-load/exposure summaries, with dataset and checkpoint coverage |
| [provisional_model/](current/provisional_model) | Independently auditable seed-42 analysis of the prior scalar cache. It remains useful for first-crossing comparisons on the common horizon, not as a substitute for the full extraction. |

Every estimate derives from already saved measurements. Nothing in this
directory is a new training run or a new counterfactual forward. The report's
fixed-bracket cross-E figures also use [cross-sparsity](../cross_sparsity)
tables. The checkpoint registry distinguishes evaluation arrays from weights.
Document and route arrays themselves stay at the source; aggregate evidence and
input digests are tracked here.

## Reproduction on an archive-mounted checkout

The analysis scripts take file arguments and do not submit jobs. The selected
and grid manifests identify the source file locations. Extract the audited
checkpoint reference tables and document arrays with
`scripts.router_mechanism_extract`; use `--endpoint-only` on the grid.
Selected-run references retain their own predecessor and horizon even when
a physical prefix checkpoint is shared. Use `scripts.router_mechanism_tokens`
with its `--expert-count` and `--dataset` filters to reduce each of the eight
(E, corpus) partitions. Use `scripts.router_mechanism_route_shards` to validate
and combine shard tables, then `scripts.router_mechanism_interval_export`
to export the full branch-referenced interval table. Model and document tests use
`scripts.router_mechanism_model` and `scripts.router_mechanism_documents`.
Endpoint selection sensitivity uses
`scripts.router_mechanism_threshold_bootstrap`. In each case, use the script's
`--help` for input arguments. Keep document draws paired across conditions
and do not substitute row-wise or token-wise resampling.

Build the replay figures with `python -m scripts.plot_router_mechanism_report`.
Rebuild the HTML from the Markdown after editing it:
`python -m scripts.render_scientific_report reports/router_mechanism_evidence.md`
(requires `markdown-it-py==4.0.0`). Its links resolve against this checkout.
