# E=1 and E=4 pretraining complete; fine-tuning pilot underway

**2026-11-28, 09:20 Eastern** · Seed 42. All three coordinators are running;
the GPU queue is limited by Slurm's per-user CPU allocation. No jobs were
visible on Nazar's account at the check.

## Full-length pretraining

Validation loss is in bits per byte (lower is better). The selection split
excludes D0; D0 is shown separately. These are measured final results, not
quadratic-fit predictions. Top-1 token accuracy was not logged.

| E | Optimizer | Transferred LR | Selected 3B LR | Validation bpb | D0 bpb | Actual final checkpoint directory basename |
|---:|---|---:|---:|---:|---:|---|
| 1 | AdamW | 0.000927323 | 0.001686938 | 0.933051 | 0.920423 | `e1-main-adamw-s42` |
| 1 | Muon | 0.001771551 | 0.001771551 | 0.926242 | 0.913711 | `e1-xfer-muon-lr0.00177-s42` |
| 4 | AdamW | 0.000645380 | 0.001280261 | 0.921024 | 0.909179 | `e4-main-adamw-s42` |
| 4 | Muon | 0.000879340 | 0.000879340 | 0.910102 | 0.898247 | `e4-xfer-muon-lr0.000879-s42` |
| 8 | AdamW | 0.000651115 | 0.001310763 | 0.912642 | 0.901014 | `e8-main-adamw-s42` |
| 8 | Muon | 0.000887386 | 0.000887386 | 0.901511 | 0.890245 | `e8-main-muon-s42` |

For E=1 and E=4, the ×4 AdamW checks were worse than ×2, bracketing the
optima. The fitted 3B AdamW LRs are 1.82× and 1.98× their transferred rates,
respectively; both bases were trained at the new rate. Both Muon fits were
within the 0.25-octave tolerance, so the completed center checkpoints were
reused. The like-for-like E=4 validation gaps versus E=8 are +0.00838 bpb
(AdamW) and +0.00859 (Muon); E=1 gaps are +0.02041 and +0.02473. These are
single-seed comparisons at fixed active, not fixed total, parameters.

E=16 finished both smoke runs and all ten 0.5B sweep trials. Measured best
short-sweep losses were **1.018625** (AdamW) and **1.000549** (Muon), versus
1.019728 and 1.003395 at E=8. The independently fitted short-run rates are
0.001122721 and 0.001603910; the provisional 3B rates are 0.000632742 and
0.000903931. The AdamW half-rate 3B trial completed at 0.920545 validation
bpb. The other five full-budget checks are queued, so neither optimizer's
E=16 3B LR or loss is settled.

## Fine-tuning pilots

| E | Rich capture check | Initial grid at snapshot | W&B |
|---:|---|---|---|
| 1 | Passed: 18 unique checkpoint files, 25.8 MB | 214/360 completed branches on scratch; 4/8 jobs completed, 2 running, 2 queued | 180 completed branch histories, from the four completed jobs |
| 4 | Passed: 18 unique checkpoint files, 193.2 MB | 3/360 completed branches (reusable canary); 8/8 grid jobs queued | 3 canary branch histories |
| 16 | Not yet eligible | Pretraining LR calibration ongoing | 2 smokes, 10 sweep trials and 1 transfer trial finished |

A branch is one length, optimizer pair, dataset, LR, and fine-tuning seed.
There are 120 trunks × 3 lengths per E in the initial grid, including the
reused StarCoderData canary. W&B uploads follow training within each job;
partly completed jobs can have newer on-disk branch results than W&B. The
canaries validated all-token summaries and matched, fixed raw-logit samples;
this pilot does not save binary fine-tuning weights or optimizer states.
No fine-tuning LR is final yet. After the initial grid, the coordinators check
for edge winners and extend only the affected LR sweeps.

Scratch: 605.0 / 1,024 GB; pool: 58.5 / 1,024 GB. There were no failed GPU
jobs in the active ledgers at this check.

**Evidence:** [E=1 transfer](../results/e1/transfer_check.json),
[E=1 LR choice](../results/e1/lr_selection_3b.json),
[E=1 base paths](../results/e1/base_manifest.json);
[E=4 transfer](../results/e4/transfer_check.json),
[E=4 LR choice](../results/e4/lr_selection_3b.json),
[E=4 base paths](../results/e4/base_manifest.json);
[E=16 sweep](../results/e16/lr_selection.json);
[E=8 baseline](pretraining_summary.md).
