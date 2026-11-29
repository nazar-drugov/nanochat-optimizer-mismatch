# Pretraining complete across all expert counts

**2026-11-28, 23:31 Eastern.** Both selected seed-42 bases are complete for
E=1, 4, 8 and 16. The E16 AdamW base finished at 23:26 on Nazar's account.
The E16 fine-tuning canary is running (30912906) under coordinator 30865260.
E1 and E4 fine-tuning pilots are complete.

## Selected base measurements

All rows use the same 3B-token budget and approximately constant active
parameter count (117.6–117.7M), with 117.6, 228.3, 375.7 and 670.7M total
parameters respectively. Loss is in bits per byte. Validation is the LR
selection split, with D0 separately held out. Top-1 token accuracy was not
logged. All measurements are final losses at the selected LR.

| E | Optimizer | Matrix LR | Validation bpb | D0 bpb |
|---:|---|---:|---:|---:|
| 1 | AdamW | 0.001686938 | 0.933051 | 0.920423 |
| 1 | Muon | 0.001771551 | 0.926242 | 0.913711 |
| 4 | AdamW | 0.001280261 | 0.921024 | 0.909179 |
| 4 | Muon | 0.000879340 | 0.910102 | 0.898247 |
| 8 | AdamW | 0.001310763 | 0.912642 | 0.901014 |
| 8 | Muon | 0.000887386 | 0.901511 | 0.890245 |
| 16 | AdamW | 0.001091307 | 0.906924 | 0.895128 |
| 16 | Muon | 0.000903931 | 0.895983 | 0.884656 |

![Final seed-42 validation and D0 loss and selected LRs](../results/e16/figures/cross_sparsity_pretraining.png)

Both optimizers improve monotonically in loss as E increases. E16 improves
on E8 by 0.005719 bpb for AdamW and 0.005528 bpb for Muon on the selection
split. Muon has lower loss at every E. AdamW's full-budget LR fit moved up
from the transported rate for all expert counts. Muon's transported rates
were retained by the agreed tolerance rule. Each new E uses one pretraining
seed, so these cross-E differences are descriptive; fine-tuning seed spread
cannot estimate pretraining-seed uncertainty. Increasing E also changes the
number of parameters stored, and hence model capacity.

## Remaining approved pilot work

| E | Fine-tuning status |
|---:|---|
| 1 | 405 completed branches; all 24 selected LR cells bracketed; W&B verified |
| 4 | 414 completed branches; all 24 selected LR cells bracketed; W&B verified |
| 8 | Original three-horizon main grid and StarCoderData long extension complete across all three pretrained seeds; WikiText long pilot seed 42 complete |
| 16 | GPU canary running, followed by initial 360-branch three-horizon grid and LR edge extensions if required |

E16 final base weights were pinned by SHA256 in the manifest. The final
AdamW training record is [jtag4230](https://wandb.ai/hgo-mit/nanochat/runs/jtag4230):
147 ordered history rows replayed from the original offline record, all 24
validation measurements and final loss verified in the cloud. The six Nazar
transfer histories and the reused hgo half-rate run were verified previously.
The selected Muon checkpoint is the center transfer trial.

Sources: [raw comparison data](../results/e16/cross_sparsity_pretraining.csv),
[E16 base manifest](../results/e16/base_manifest.json),
[E16 LR selection](sparsity_e16_pretrain_lr_selected.md),
[dense pilot](sparsity_e1_finetune_pilot_complete.md),
[E4 pilot](sparsity_e4_finetune_pilot_complete.md), and
[E8 matched-learning analysis](matched_learning_analysis.md).

**Update, 2026-11-29 09:26 Eastern:** The E16 pilot is complete with all 414 branches verified online. See the [E16 final pilot report](sparsity_e16_finetune_pilot_complete.md).
