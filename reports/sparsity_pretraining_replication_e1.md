# Dense-control pretraining replication complete — E=1

**2026-12-02.** Both pretrained optimizers now have complete seed
42, 43 and 44 E1 models. The two newly replicated AdamW and Muon
models per seed finished their 3B-token budgets and are pinned for
selected-LR fine-tuning. The replication coordinator has advanced
to the StarCoderData seed-43 fine-tuning stage.

## Final pretraining losses

Losses below are bits per byte (bpb); lower is better. The validation
split used to select the original LR is separate from held-out D0.
The LR was fixed at the independently selected E1 seed-42 optimum
for each optimizer before launching seeds 43 and 44.

| Optimizer | Pretraining seed | Matrix LR | Validation bpb | Held-out D0 bpb |
|---|---:|---:|---:|---:|
| AdamW | 42 | .001686938 | .933051 | .920423 |
| AdamW | 43 | .001686938 | .932103 | .919491 |
| AdamW | 44 | .001686938 | .932556 | .919826 |
| Muon | 42 | .001771551 | .926242 | .913711 |
| Muon | 43 | .001771551 | .925933 | .913207 |
| Muon | 44 | .001771551 | .926517 | .913823 |

| Optimizer | Mean validation bpb ± sample SD | Mean D0 bpb ± sample SD |
|---|---:|---:|
| AdamW | .932570 ± .000474 | .919913 ± .000472 |
| Muon | .926231 ± .000292 | .913580 ± .000328 |

Muon has lower final loss on both evaluation splits in every paired
seed. The mean AdamW-minus-Muon differences are .006339 ± .000411 bpb
on validation and .006333 ± .000356 bpb on D0 (SD across the three
paired seed differences). The maximum within-optimizer spread is
below .001 bpb on either split. This is evidence of consistent
pretraining performance differences under the fixed-LR dense-control
protocol, conditional on three initialization seeds. The fine-tuning
forgetting effect requires the completed replications and is a
separate scientific question.

[Six final pretraining records and paths](../results/sparsity_pretraining_replication_e1/final_pretraining.csv) ·
[Means and SDs](../results/sparsity_pretraining_replication_e1/final_pretraining_means.csv) ·
[All 144 evaluation observations](../results/sparsity_pretraining_replication_e1/evaluation_history.csv).

## Checkpoint and protocol verification

All six source result records and endpoint metadata agree with a
budget of 3,000,238,080 training tokens in 11,445 steps, batch size
262,144, 496-step warmup and final 20% linear decay. The E1 model is
117,643,520 parameters, with one expert, zero auxiliary and router
z-loss coefficients, and routing-loss gradients disabled. The
metadata agree on architecture, 100 training-shard identities,
GPT-2 tokenizer file hashes, final training-stream data fingerprint,
and the distinct validation and D0 file hashes. Each run has 24
finite evaluation records including step zero and the endpoint; the
final losses agree exactly between the result history and checkpoint
metadata.

The merged [base manifest](../results/sparsity_pretraining_replication_e1/base_manifest.json)
is an exact copy of the coordinator's verified pin manifest, with
the original seed-42 entries preserved. The selected Muon seed-42
base is the earlier transfer-check directory
`e1-xfer-muon-lr0.00177-s42`, rather than a new duplicate run.
All other physical run directories have the corresponding logical
`e1-main-<optimizer>-s<seed>` name. The six final model, optimizer,
metadata and routing checkpoint files exist at their recorded paths.
This audit checks file existence, metadata and manifest identity;
the model-weight SHA256 values are the coordinator's verified pins
and were not recomputed in this second inspection.

The lead agent independently verified the four new W&B runs against
all 24 source validation/held-out observations, final step and
metrics. The original seed-42 W&B runs were previously verified.

[Source identities, model configuration and manifest provenance](../results/sparsity_pretraining_replication_e1/provenance.json).
