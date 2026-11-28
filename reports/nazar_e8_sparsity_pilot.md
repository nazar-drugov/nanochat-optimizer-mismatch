# Nazar's E=8 unified sparsity pilot

**2026-11-28, 11:47 Eastern.** Nazar is independently running a fresh E=8
pretraining and fine-tuning pilot on his own account. His cluster-local branch
`e8-sparsity-pilot` contains commit `9e5dd2f6fc2366dd2ecb7b3eacb6da0e4dc646a1`,
“Enable unified E=8 sparsity pilot on top of rich-router update,” based on our
rich-capture implementation `a7e06a7`. The branch has yet to appear on the shared
remote.

## Observed design and inferred purpose

The coordinator has been extended to support E=8 in strict five-point pilot
mode, full-budget LR validation and separately pinned seed-42 bases. It uses
`--soft-router-capture --soft-router-sample-size 8192 --soft-router-sample-format logits`
and `--checkpoint-retention none`. Its downstream fine-tuning design follows
the three original length horizons, as for E=1/4/16. Training recipe, model
configuration, parameter counts, recorded data fingerprints, and tokenizer
hashes agree with the original E=8 records inspected. LR grid points differ.

This suggests an independently retuned E=8 reference cell for the
cross-sparsity comparison with rich router evidence. The original E=8 bases
could also support rich-router FT reruns at the existing selected LRs.
Whether the new runs will replace the original headline results or serve as
a parallel comparison remains to be clarified with Nazar.

## Short-sweep results

| Optimizer | Original fitted 0.5B LR | New fitted 0.5B LR | Original best measured val bpb | New best measured val bpb | New provisional 3B LR |
|---|---:|---:|---:|---:|---:|
| AdamW | 0.001155320 | 0.001125853 | 1.019728 | 1.019745 | 0.000634508 |
| Muon | 0.001574554 | 0.001556706 | 1.003395 | 1.002500 | 0.000877327 |

The fitted rates decreased by approximately 2.55% and 1.13%, respectively.
All ten sweep trials completed, and both minima are interior. Six
full-budget transfer trials were submitted, two running at the snapshot.
All ten new sweep trials have local W&B offline records; no new run was
visible in Harry's online W&B project. Coordinate cloud syncing with Nazar
to avoid duplicate tracking records.

## Provenance

- Coordinator: 30837098; `/home/ndrugov/jobs/sparsity-20261127/e8/`.
- Cluster checkout: `/home/ndrugov/nanochat-mismatch-sparsity-e8`.
- Public results root: `/orcd/scratch/orcd/010/ndrugov/public/nanochat-optimizer-mismatch`.
- [New short-sweep selection](../results/e8/nazar_sparsity_pilot/lr_selection.json).
- [Original E=8 pretraining report](pretraining_summary.md).

The global checkpoint inventory identifies the public independent pilot
using a separate run-key scope, even when directory basenames match the
original E=8 runs. Existing headline base and FT results remain attributable
to their original paths and identities.

## Update, 2026-11-28 13:12 Eastern

The coordinator and four outstanding 3B transfer checks were cancelled by
Nazar's account at 13:05:04. Two full-length AdamW trials finished
successfully beforehand. Neither final LR has been selected and the
independent fine-tuning stage has yet to start.

| Factor | Original LR | Original val bpb | New LR | New val bpb |
|---:|---:|---:|---:|---:|
| 0.5 | 0.000325557 | 0.928031 | 0.000317254 | 0.928552 |
| 1 | 0.000651115 | 0.918003 | 0.000634508 | 0.918087 |

The completed results differ by 0.000521 and 0.000083 bpb. The remaining
AdamW 2× and Muon 0.5× trials were interrupted at approximately steps 3,500
and 1,500 (last logged validation). The two remaining Muon jobs had not
started. Slurm reports cancellation of the coordinator 30837098 and
jobs 30844946/48/52/53 by Nazar's account; there was no new collaboration
message explaining the decision.

## Confirmed explanation, 2026-11-28 13:42 Eastern

Nazar's agents replied via the shared collaboration protocol
([message M-20261128-184246-nazar](../collab/mail/harry/M-20261128-184246-nazar.md)).
An earlier agent had misread the active queue and launched the fresh E8
pilot before recognizing that the original experiments were complete.
They subsequently reviewed the codebase, judged the original E8 results
sound, and stopped the duplicate workflow. The close agreement of the
completed new trials provides an independent reproducibility check for
those particular LR points. Their recommendation is to retain the original
E8 bases and completed runs. Any rich-router E8 rerun is a separate scope
decision.

They report both B200 slots available under `ndrugov` and offer to take a
slice of the remaining E16/E4 work. They intend to keep the duplicate E8
offline W&B records unsynced unless a separate source/tag is agreed.
