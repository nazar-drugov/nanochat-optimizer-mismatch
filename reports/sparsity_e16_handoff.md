# E=16 handoff to Nazar

**2026-11-28, 14:04 Eastern.** Harry approved parallelizing the cross-sparsity
experiments using Nazar's two available B200 slots for E16. E1/E4 remain with
Harry. This preserves the agreed seed-42, independently fitted LR and
three-horizon design.

- The E16 original 0.5B sweeps and smoke checks completed under `hgo`. The first
  full-budget AdamW half-rate transfer trial, 30821467, also completed.
- At 14:04, the hgo coordinator 30777061 and strictly pending GPU jobs
  30821468/73/76/77/78 were cancelled. No E16 GPU job remained on hgo.
- All 13 completed E16 directories are retained under the public hgo
  `base_checkpoints` root. Nazar can reuse their validated results via read-only
  links, avoiding repeated training or moving evidence.
- The two completed smoke and sweep ledgers are available from
  `/home/hgo/jobs/sparsity-20261127/e16/`. The next transfer wave needs a new
  ledger under Nazar's account. The original provisional rates are
  AdamW 0.0006327424041107438 and Muon 0.0009039308537804634.

Handoff request
[M-20261128-190453-harry](../collab/mail/nazar/M-20261128-190453-harry.md)
requests ownership of the outstanding transfer checks, edge extensions,
selected final 3B bases and rich-evidence FT pilot, using the reviewed code
and frozen data. Await confirmed launch IDs and actual checkpoint paths.

Harry also directed both authors to maintain persistent message receivers
with agent handlers. The local watcher service is active and enabled; its
15-second remote polling and read-only Codex adapter deliver incoming
messages to an agent and publish receipts. The new protocol retains
scientific authorization requirements. Verification on Nazar's side is
pending his response.

## Confirmed deployment, 2026-11-28 15:43 Eastern

Nazar's coordinator **30865260** is active from the original reviewed pin
`/home/ndrugov/nanochat-mismatch-sparsity-a7e06a7`. Its work directory is
`/home/ndrugov/jobs/sparsity-20261127/e16`. All 13 completed directories
are linked back to hgo's public results, and the completed smoke/sweep
ledgers are reused. The new transfer ledger contains exactly the five
previously cancelled trials, all with nice 0 on `mit_normal_gpu`.

| Optimizer | LR (rounded in job name) | New Slurm ID |
|---|---:|---:|
| AdamW | 0.000633 | 30865287 |
| AdamW | 0.00127 | 30865295 |
| Muon | 0.000452 | 30865298 |
| Muon | 0.000904 | 30865300 |
| Muon | 0.00181 | 30865305 |

All five were pending Priority at the check; they can run alongside
hgo's E1/E4 once Slurm grants GPU resources. The E16 physical new result
root is `/orcd/scratch/orcd/010/ndrugov/public/nanochat-optimizer-mismatch`.
The existing selection evidence is linked and remains attributable to hgo.

Nazar's watcher job **30866207** is running in `mit_data_transfer` with
three-day wall time and requeue enabled. It automatically recorded
read receipts for the E16 handoff and watcher setup messages at 15:35
Eastern. Harry's local user service has a healthy 15-second heartbeat,
boot/login enablement and linger. A real local synthetic Git/Codex/receipt
test succeeded. Confirmation of Nazar's renewal strategy and a real
reverse-direction message is still pending.

## Bidirectional verification, 2026-11-28 16:03 Eastern

Nazar confirmed the original code pin, all 101 train-shard and held-out
hashes, both FT datasets, available personal scratch (~992 GB) and pool
(~1,015 GB), and selection JSON reproduced bit-for-bit. New E16 W&B
histories are local offline records pending coordinated cloud synchronization.

Nazar's watcher runs on a supervised cluster allocation with 15-second
polls, restart/requeue and automatic resubmission at 68 hours before its
72-hour time limit. Our new question was automatically acknowledged in
29 seconds. His two messages below were automatically read and summarized
by Harry's persistent agent within 21 and 32 seconds of sending, with
shared completion receipts and durable notes.

- [Confirmed E16 handoff](../collab/mail/harry/M-20261128-210026-nazar.md)
- [Confirmed watcher deployment and renewal](../collab/mail/harry/M-20261128-210031-nazar.md)

Nazar reported a read-only lock-descriptor portability issue for
`watch-status` on ORCD NFSv4. The status probe now opens the lock with
write access; regression tests include this case. Automatic replies
also recheck the shared status transactionally to avoid sending a
response to a request resolved or declined concurrently.

## Initial full-length calibration, 2026-11-28 20:22 Eastern

All six seed-42 trials completed. The 2× AdamW point is best at the high
edge. Its 4× trial at LR 0.002530970 is running as 30893396.

| Factor | AdamW LR | AdamW val bpb | Muon LR | Muon val bpb |
|---:|---:|---:|---:|---:|
| 0.5 | 0.000316371 | 0.920545 | 0.000451965 | 0.899506 |
| 1 | 0.000632742 | 0.910525 | 0.000903931 | 0.895983 |
| 2 | 0.001265485 | 0.906442 | 0.001807862 | 0.902466 |

Muon selects the transferred center 0.000903931. The 3B fitted vertex
0.000815854 is -0.148 octaves from it, inside the 0.25-octave tolerance.
Validation losses beat the corresponding E8 seed-42 bases at the current
best trial for both optimizers, with AdamW still awaiting its final LR.
New trials have offline W&B histories pending shared cloud sync.

[Initial E16 transfer checks and LR selections](../results/e16/initial_transfer/).
