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
