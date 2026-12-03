# Pretraining replication across sparsity

**2026-12-03.** All 24 pretrained bases are complete (four expert
counts × two optimizers × three initialization seeds). Muon achieves
lower final validation and held-out D0 loss than AdamW in all twelve
paired seed comparisons. Increasing expert count reduces both losses
for every optimizer and seed. The replicated fine-tuning grids remain
in progress.

## Final validation and D0 losses

Each base processes 3,000,238,080 training tokens in 11,445 steps.
Matrix LRs were selected independently for each optimizer and expert
count using the seed-42 validation split, then frozen for seed 43
and 44. Loss is measured in bits per byte (bpb). D0 is a separate
held-out pretraining split used for evaluating forgetting during
fine-tuning.

| E | Optimizer | Matrix LR | Validation bpb | Held-out D0 bpb |
|---:|---|---:|---:|---:|
| 1 | AdamW | 0.00168693777 | 0.932570 ± 0.000474 | 0.919913 ± 0.000472 |
| 1 | Muon | 0.00177155145 | 0.926231 ± 0.000292 | 0.913580 ± 0.000328 |
| 4 | AdamW | 0.00128026078 | 0.920771 ± 0.001636 | 0.908613 ± 0.001676 |
| 4 | Muon | 0.000879340187 | 0.909482 ± 0.000543 | 0.897710 ± 0.000592 |
| 8 | AdamW | 0.00131076335 | 0.914127 ± 0.002535 | 0.902460 ± 0.002668 |
| 8 | Muon | 0.000887386033 | 0.901010 ± 0.000514 | 0.889504 ± 0.000774 |
| 16 | AdamW | 0.00109130733 | 0.909391 ± 0.002733 | 0.897584 ± 0.002624 |
| 16 | Muon | 0.000903930854 | 0.896556 ± 0.000786 | 0.885197 ± 0.000827 |

Values are mean ± sample SD over three pretrained initialization
seeds, 42–44. Within each optimizer, E1 to E16 produces monotonic loss
improvement even at the individual seed level. AdamW has greater
sample seed variation than Muon at each E on both splits.

![Replicated final loss and paired Muon advantage by expert count](../results/cross_sparsity_pretraining_replication/pretraining_by_sparsity.png)

The first two panels show the group means with seed SD bars and
individual seeds (circle 42, triangle 43, square 44). The third
panel uses seed-paired optimizer differences.

[All 24 raw final records and source checkpoint paths](../results/cross_sparsity_pretraining_replication/final_pretraining.csv) ·
[Means, SDs and parameter counts](../results/cross_sparsity_pretraining_replication/final_pretraining_means.csv).

## Paired optimizer advantage

The positive difference AdamW minus Muon denotes lower loss with
Muon. Each difference is computed at the same E and seed, before
mean and sample SD aggregation.

| E | Validation gap (bpb) | D0 gap (bpb) |
|---:|---:|---:|
| 1 | .006339 ± .000411 | .006333 ± .000356 |
| 4 | .011289 ± .001738 | .010903 ± .001969 |
| 8 | .013117 ± .003001 | .012956 ± .003371 |
| 16 | .012835 ± .002836 | .012387 ± .002770 |

The Muon advantage is larger for every sparse architecture than for
the dense control at the mean level. It peaks at E8 in these
measurements and declines slightly at E16, with appreciable
seed-to-seed spread. The available seeds provide descriptive
replication evidence rather than a precise scaling law for the
optimizer gap. These are performance comparisons at independently
selected rates; the experiment does not isolate the LR-independent
effect of an optimizer or establish a causal forgetting mechanism.

[Per-seed paired advantages](../results/cross_sparsity_pretraining_replication/paired_muon_advantage.csv) ·
[Paired gap summaries](../results/cross_sparsity_pretraining_replication/paired_muon_advantage_means.csv).

## Comparable training budgets and model size

| E | Total parameters | Active parameters (including embeddings) |
|---:|---:|---:|
| 1 | 117,643,520 | 117,643,520 |
| 4 | 228,254,720 | 117,662,720 |
| 8 | 375,736,320 | 117,688,320 |
| 16 | 670,699,520 | 117,739,520 |

All six bases within each E share architecture and other saved
training settings. Across architectures the active parameter
count is approximately constant, while total capacity increases.
Routing is structurally fixed at E1 and both auxiliary router
losses are disabled. E≥4 uses active balance loss .01 and z-loss
.001.

All 24 audited sources have matching saved training-shard lists,
tokenizer file hashes, distinct validation and D0 hashes, and final
training-stream data fingerprints. The common recipe includes batch
size 262,144, a 496-step warmup and a final 20% linear decay.
Every source result and final checkpoint metadata agrees on its
matrix LR, seed, optimizer, token budget and final losses, with
24 finite paired validation/D0 observations per run.

## Provenance and replication coverage

The E1, E4 and E16 source audits are reported separately in their
[original dense-control](sparsity_pretraining_replication_e1.md),
[four-expert](sparsity_pretraining_replication_e4.md) and
[sixteen-expert](sparsity_pretraining_replication_e16.md) milestones.
Their new seed-43/44 W&B histories have all 24 paired evaluation
observations, final step and endpoint values verified against the
authoritative saved source files. Original seed-42 checkpoint
identities are preserved, including Muon transfer-check aliases.
The new E4/E16 checkpoints reside in the pool-direct storage paths;
E16 seed-42 bases retain their original Nazar paths.

E8 uses the six original completed experiment paths in the global
registry, as described in the
[original pretraining summary](pretraining_summary.md). All six E8
source results and final metadata were independently rechecked in
this consolidation, including every recorded validation and
held-out loss. E8 pretraining used the earlier logging schema:
its metadata record active auxiliary and z-loss coefficients but
predate the later explicit routing-loss disable flag. Historical
pretraining W&B records were organized and verified on November 26;
the E8 cloud histories were not freshly queried for this report.
The newer E1/E4/E16 replication histories have the stronger recent
source-versus-cloud verification described above.

The consolidated manifest preserves all actual physical checkpoint
paths and model SHA256 pins, including the original E8 hashes
recorded by valid fine-tuning runs. The source audit verified
checkpoint existence and metadata; no model was loaded and the
large model files were not rehashed in this second inspection.

[All 24 base pins](../results/cross_sparsity_pretraining_replication/base_manifest.json) ·
[576 recorded pretraining evaluation observations](../results/cross_sparsity_pretraining_replication/evaluation_history.csv) ·
[Source audit provenance](../results/cross_sparsity_pretraining_replication/provenance.json).

The complete pretraining cohort establishes the base-model
replication prerequisite. The approved selected-LR fine-tuning
replicas will assess optimizer mismatch and routing dynamics across
pretrained initializations.
