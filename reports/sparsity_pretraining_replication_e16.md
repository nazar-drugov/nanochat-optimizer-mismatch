# Pretraining replication complete — E=16

**2026-12-03 Eastern.** Both pretrained optimizers now have complete seed
42, 43 and 44 E16 models. The four new seed-43/44 runs completed their 3B-token
budgets and are included in the verified six-base manifest for selected-LR
fine-tuning. The original two seed-42 checkpoints remain on Nazar's scratch;
the four new replicas are on Harry's pool-direct output path.

## Final pretraining losses

Losses are bits per byte (bpb); lower is better. Validation is the LR-selection
split and D0 is its separate, deduplicated held-out subset. The LR per optimizer
was fixed at its independently selected E16 seed-42 rate before launching
seeds 43 and 44; no new LR search was done for these seeds.

| Optimizer | Pretraining seed | Matrix LR | Validation bpb | Held-out D0 bpb |
|---|---:|---:|---:|---:|
| AdamW | 42 | .001091307 | .906924 | .895128 |
| AdamW | 43 | .001091307 | .908921 | .897274 |
| AdamW | 44 | .001091307 | .912329 | .900349 |
| Muon | 42 | .000903931 | .895983 | .884656 |
| Muon | 43 | .000903931 | .897453 | .886149 |
| Muon | 44 | .000903931 | .896233 | .884786 |

| Optimizer | Mean validation bpb ± sample SD | Mean D0 bpb ± sample SD |
|---|---:|---:|
| AdamW | .909391 ± .002733 | .897584 ± .002624 |
| Muon | .896556 ± .000786 | .885197 ± .000827 |

Muon has lower final loss on both splits in all three paired seeds. The mean
AdamW-minus-Muon differences are .012835 ± .002836 bpb on validation and
.012387 ± .002770 bpb on D0 (SD across paired seed differences). The
within-optimizer validation ranges are .005405 bpb for AdamW and .001470 bpb
for Muon; D0 ranges are .005221 and .001493 bpb respectively. AdamW therefore
shows greater spread in this three-seed sample. Since seed 42 was trained under
Nazar's account and seeds 43/44 under Harry's, the seed spread is descriptive
and cannot separate initialization from account/hardware or numerical variation.
Each optimizer pair within a seed used the same account. The fine-tuning
forgetting effect is a separate scientific question requiring its own
replication analysis.

[Six final pretraining records and paths](../results/sparsity_pretraining_replication_e16/final_pretraining.csv) ·
[Means and SDs](../results/sparsity_pretraining_replication_e16/final_pretraining_means.csv) ·
[Paired seed differences](../results/sparsity_pretraining_replication_e16/paired_differences.csv) ·
[All 144 evaluation observations](../results/sparsity_pretraining_replication_e16/evaluation_history.csv).

## Checkpoint and protocol verification

All six source result records and final checkpoint metadata agree on
3,000,238,080 training tokens in 11,445 steps, batch size 262,144, device batch
32, 496-step warmup, 20% linear decay, weight decay .1 and gradient clipping
1.0. The E16 architecture uses 16 experts in each of 10 MoE layers, 670,699,520
total parameters and 117,739,520 active parameters including embeddings,
the usual auxiliary balancing coefficient .01 and router z-loss coefficient
.001. The model configurations, 100 training-shard names/sizes, tokenizer
file hashes (despite distinct cache directories), final training-stream data
fingerprint, validation and D0 file hashes, and parameter counts match across
accounts. Every run has 24 finite, ordered evaluation observations including
step zero and the final checkpoint; the result history and checkpoint metadata
agree exactly on endpoint losses.

The [merged six-base manifest](../results/sparsity_pretraining_replication_e16/base_manifest.json)
is an exact byte copy of the replication coordinator's manifest. Both seed-42
entries match the original frozen [cross-sparsity manifest](../results/cross_sparsity/base_manifest.json).
The original selected Muon seed-42 base is the transfer-center checkpoint
`e16-xfer-muon-lr0.000904-s42`, not another E16 run, and AdamW is the fitted-LR
`e16-main-adamw-s42`. Both original directories are in
`/orcd/scratch/orcd/010/ndrugov/public/nanochat-optimizer-mismatch/base_checkpoints/`.
The four new model directories are in
`/orcd/pool/006/hgo/nanochat-optimizer-mismatch/results/base_checkpoints/`.
All six final model, optimizer, metadata and routing files exist and are
nonempty. The hashes in the manifest are the coordinator's verified model
pins; this second read-only audit did not rehash the multi-GB tensor files.

The lead agent verified the four new W&B histories against all 24 source
validation/D0 observations, final step and endpoint metrics. This audit
independently matched the source-history digests to those verification
records. The original seed-42 histories had already been verified: AdamW
[jtag4230](https://wandb.ai/hgo-mit/nanochat/runs/jtag4230) and Muon
[mlaqb1ma](https://wandb.ai/hgo-mit/nanochat/runs/mlaqb1ma), the latter with
one previously documented identical duplicate step-8,000 cloud validation
row. The source history remains authoritative, with 24 observations per run.

[Source identities, W&B verification records, model configuration and manifest provenance](../results/sparsity_pretraining_replication_e16/provenance.json).
