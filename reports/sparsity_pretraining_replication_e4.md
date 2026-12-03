# Four-expert pretraining replication complete — E=4

**2026-12-03.** Both pretrained optimizers now have complete seed
42, 43 and 44 E4 models. The four newly replicated models finished
their fixed 3B-token pretraining budgets on December 2. The coordinator
has pinned them and advanced to StarCoderData seed-43 fine-tuning.

## Final pretraining losses

Losses are bits per byte (bpb), with lower values better. The
validation split used to select the seed-42 LR is separate from D0.
All three seeds use the same selected E4 matrix LR within each
optimizer.

| Optimizer | Pretraining seed | Matrix LR | Validation bpb | Held-out D0 bpb |
|---|---:|---:|---:|---:|
| AdamW | 42 | .001280261 | .921024 | .909179 |
| AdamW | 43 | .001280261 | .922265 | .909932 |
| AdamW | 44 | .001280261 | .919023 | .906727 |
| Muon | 42 | .000879340 | .910102 | .898247 |
| Muon | 43 | .000879340 | .909085 | .897075 |
| Muon | 44 | .000879340 | .909260 | .897807 |

| Optimizer | Mean validation bpb ± sample SD | Mean D0 bpb ± sample SD |
|---|---:|---:|
| AdamW | .920771 ± .001636 | .908613 ± .001676 |
| Muon | .909482 ± .000543 | .897710 ± .000592 |

Muon has lower loss on both splits for each paired seed. The
AdamW-minus-Muon differences are .011289 ± .001738 bpb on validation
and .010903 ± .001969 bpb on D0 (SD across the three paired seed
differences). Variation is greater for AdamW than for Muon across
these seeds, but the ordering is consistent.

Both optimizers also have lower mean pretraining loss than their
[E1 counterparts](sparsity_pretraining_replication_e1.md). The E4
validation improvements relative to E1 are .011799 bpb for AdamW
and .016749 for Muon. D0 improves by .011301 and .015870 bpb
respectively. The comparison conditions on the trained architectures
and their independently selected LRs; total parameters and active
router losses change with E. The pretraining differences do not
establish the subsequent optimizer-mismatch effect.

[Six final source records and checkpoint paths](../results/sparsity_pretraining_replication_e4/final_pretraining.csv) ·
[Means and SDs](../results/sparsity_pretraining_replication_e4/final_pretraining_means.csv) ·
[All 144 evaluation observations](../results/sparsity_pretraining_replication_e4/evaluation_history.csv).

## Checkpoint and protocol verification

All six source result records and endpoint metadata agree on
3,000,238,080 tokens in 11,445 steps, batch size 262,144, 496-step
warmup and final 20% linear decay. All ten MoE layers have four
experts, use active auxiliary balance and router z-loss coefficients
.01 and .001, and share the same architecture configuration across
seeds and optimizers. The model has 228,254,720 total parameters
and 117,662,720 active parameters including embeddings, close to the
E1 dense control's active parameter count.

Across all E4 bases and the six E1 bases, the metadata agree on
the 100 training-shard identities, GPT-2 tokenizer file hashes,
final training-stream fingerprint and the distinct validation and
D0 hashes. Each E4 run has 24 finite validation/held-out evaluations,
including step zero and the endpoint. The final losses agree
exactly between result records and checkpoint metadata.

The merged [base manifest](../results/sparsity_pretraining_replication_e4/base_manifest.json)
is an exact copy of the coordinator's verified pin manifest. Seed-42
entries are unchanged: the Muon base uses its original transfer
checkpoint directory `e4-xfer-muon-lr0.000879-s42`. The seed-43/44
replicas are stored directly in the pool:

```
/orcd/pool/006/hgo/nanochat-optimizer-mismatch/results/base_checkpoints/
```

The six final model, optimizer, metadata and routing files exist at
the manifest-derived paths. The model SHA256 values are the
coordinator's verified pins; this second source audit did not
rehash the large model files.

The lead agent independently verified the four new W&B runs against
all 24 source validation/held-out observations, final step and
metrics. The seed-42 W&B histories were previously verified.

[Source identities, model configuration and manifest provenance](../results/sparsity_pretraining_replication_e4/provenance.json).
