# E16 WikiText seed-44 cross-account handoff completed

**2026-12-04, 05:36 Eastern.** Nazar completed all 60 approved selected-LR
fine-tuning endpoints on his allocation in 13 grouped GPU jobs, all with
Slurm exit 0:0. This is one pretraining-seed slice of the E16 WikiText
replication, not the final three-base cohort.

| Check | Verified |
|---|---:|
| Completed endpoint branches | 60/60 |
| Scheduler groups completed normally | 13/13 |
| Exact selected LR, base checkpoint pin and measured schedule | 60/60 |
| Train/held-out data hashes and paired FT-seed stream fingerprints | 60/60 |
| Rich router capture policy, no new weights | 60/60 |
| Exact online W&B source digests, checkpoint steps and final summaries | 60/60 |
| Canonical Nazar-owned registry records | 60/60 |

Harry approved the allocation transfer on Dec. 3. The original CPU
coordinator was replaced with the independently reviewed external wave gate
(`b5f2654`); all 13 already-submitted HGO seed43 child jobs were preserved.
The training code remained `19e70f1`, and the exact HGO seed44 base checkpoints
and frozen seed42 winning LRs were used. No LR sweep, new scientific
treatment, or duplicate run was introduced. The external gate has already
validated all 60 results; the ordinary joint fixed-LR comparison will run
after the HGO seed43 wave finishes.

Nazar’s actual result root differed from the initial proposed location by
a nested handoff directory. We reconciled the path without moving or
retraining any results. The registry now explicitly inventories the
canonical nested root with deduplication (reviewed `4c88dfc`).

The external jobs did not initially appear in the shared W&B project.
Six HGO CPU-only backfill batches used the authoritative saved metrics
and stable run IDs to repair this. The first batch's immediate verification
lagged W&B ingestion, but the delayed independent audit passed. All 60
external results now match online source digests, steps and summaries.
No training compute was repeated.

- [Raw 60 endpoint results](../results/sparsity_finetuning_replication_e16_wikitext_nazar/replicas.jsonl)
- [Exact W&B digest verification](../results/sparsity_finetuning_replication_e16_wikitext_nazar/verified.json)
- [Audit, job IDs and provenance](../results/sparsity_finetuning_replication_e16_wikitext_nazar/audit.json)
- [Global registry](../CHECKPOINTS.md), including actual owner and path.

The E16 WikiText seed43 wave remains under HGO. Report the complete
three-base scientific comparison only after both waves and joint data
audit finish.
