# E=16 full-budget pretraining LR selection

**2026-11-28, 22:22 Eastern.** The AdamW 4× trial bracketed the optimum.
Both seed-42 full-budget matrix LRs are now selected. The Muon center
checkpoint will be reused. The new AdamW base is running as Slurm
30903555 under Nazar's E16 coordinator; final base performance awaits
completion.

| Factor | AdamW LR | AdamW val bpb | Muon LR | Muon val bpb |
|---:|---:|---:|---:|---:|
| 0.5 | 0.000316371 | 0.920545 | 0.000451965 | 0.899506 |
| 1 | 0.000632742 | 0.910525 | 0.000903931 | 0.895983 |
| 2 | 0.001265485 | 0.906442 | 0.001807862 | 0.902466 |
| 4 | 0.002530970 | 0.916617 | — | — |

The local full-budget log₂ LR fit yields **0.001091307** for AdamW, +0.786
octaves relative to the transferred rate and close to the 0.5B optimum
(0.001122721). The measured minimum is at 2×; the fitted optimum is used
for the final base. Muon's formal vertex **0.000815854** is −0.148
octaves from the transferred rate, so the agreed ±0.25 octave rule keeps
**0.000903931**.

For context, these are the comparable seed-42 validation results across
expert counts. E16 AdamW is the best measured calibration trial. The other
values are selected-base measurements.

| E | AdamW val bpb | Muon val bpb |
|---:|---:|---:|
| 1 | 0.933051 | 0.926242 |
| 4 | 0.921024 | 0.910102 |
| 8 | 0.912642 | 0.901511 |
| 16 | 0.906442 | 0.895983 |

The data are matched on active parameter count and token budget. Each
new architecture has one pretraining seed. D0 remains excluded from LR
selection.

Sources are the [final E16 LR selections](../results/e16/lr_selection_3b.json),
[transfer measurements](../results/e16/transfer_check.json)
and [handoff](sparsity_e16_handoff.md).

## W&B verification

The six Nazar transfer runs are now present as finished runs with their
original IDs in `optimizer-mismatch-e16/pretrain/transfer`. The local
`wandb sync` command returned success before cloud history appeared,
so the saved training histories were replayed through the SDK using
the same IDs. Verified every expected validation measurement and final
loss against the offline records. The two center runs each show one
additional identical step-8,000 validation row in the cloud history.

| Trial | W&B ID | Original history rows |
|---|---|---:|
| AdamW 1× | [am4luur6](https://wandb.ai/hgo-mit/nanochat/runs/am4luur6) | 147 |
| AdamW 2× | [0k1uzpve](https://wandb.ai/hgo-mit/nanochat/runs/0k1uzpve) | 140 |
| AdamW 4× | [8al2zeeh](https://wandb.ai/hgo-mit/nanochat/runs/8al2zeeh) | 140 |
| Muon 0.5× | [il1fj54f](https://wandb.ai/hgo-mit/nanochat/runs/il1fj54f) | 140 |
| Muon 1× | [mlaqb1ma](https://wandb.ai/hgo-mit/nanochat/runs/mlaqb1ma) | 147 |
| Muon 2× | [oo0fkqqr](https://wandb.ai/hgo-mit/nanochat/runs/oo0fkqqr) | 140 |

The reused Harry AdamW half-rate run already had an online history
([i96ejcma](https://wandb.ai/hgo-mit/nanochat/runs/i96ejcma)).

**Update, 23:31 Eastern:** AdamW final base completed at 0.906924 validation bpb. See the [final cross-sparsity comparison](sparsity_pretraining_complete.md).
