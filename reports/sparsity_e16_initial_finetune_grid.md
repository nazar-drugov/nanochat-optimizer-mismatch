# E=16 initial fine-tuning grid

**2026-11-29, 08:22 Eastern.** Seed-42 bases with fine-tuning seeds 1–3.
All 360 initial branches completed successfully; six horizon analyses contain
60 records each and zero divergent runs. Rich-router capture
passed the GPU canary (18 unique NPZs, 423,748,852 bytes). The first LR
edge extension is running. W&B verification has confirmed the preceding 347
branches; newer branches are syncing.

## Provisional endpoint LR selections

Matrix LRs are in units of 10^-3 with mean final D1 NLL in parentheses.
An asterisk marks an upper-edge winner.

### starcoderdata

| Pretrain → fine-tune | 60 | 240 | 960 |
|---|---:|---:|---:|
| adamw → adamw | 1.0913 (1.57583) * | 1.0913 (1.32864) * | 1.0913 (1.15452) * |
| adamw → muon | 0.9039 (1.63963) * | 0.9039 (1.31927) * | 0.9039 (1.12366) * |
| muon → adamw | 0.5457 (1.65720) | 0.5457 (1.35504) | 0.5457 (1.16089) |
| muon → muon | 0.9039 (1.58110) * | 0.9039 (1.28640) * | 0.9039 (1.10510) * |

Minimum selected-cell endpoint learning support (nats/token): 1.15472 / 1.46674 / 1.66200.

### wikitext103

| Pretrain → fine-tune | 60 | 240 | 720 |
|---|---:|---:|---:|
| adamw → adamw | 0.2728 (3.02651) | 0.5457 (2.91689) | 0.5457 (2.79982) |
| adamw → muon | 0.9039 (3.02634) * | 0.9039 (2.90943) * | 0.9039 (2.78167) * |
| muon → adamw | 0.1364 (3.00949) | 0.2728 (2.91239) | 0.2728 (2.80449) |
| muon → muon | 0.4520 (2.98847) | 0.4520 (2.87200) | 0.4520 (2.75035) |

Minimum selected-cell endpoint learning support (nats/token): 0.13147 / 0.23038 / 0.33859.

Three StarCoderData pairs and WikiText AdamW→Muon require the approved
2× edge expansion. The four jobs (30946395/96/97 and 30946400)
add 36 branches. At this snapshot 19 extension branches are complete.
The coordinator will rerun selection after the extension.

[Initial analysis JSON and extension plan](../results/e16/initial_grid/) ·
[Pretraining manifest](../results/e16/base_manifest.json).

**Final update, 09:26 Eastern:** Both extension waves completed, all 24 LR winners are interior, and 414/414 W&B histories verified. See [final pilot report](sparsity_e16_finetune_pilot_complete.md).
