# Long horizons and pretrained-seed replication

**Agreed 2026-11-29.** Scientific goal: determine whether the cross-sparsity
learning–forgetting/mismatch and route-replay findings persist over longer,
independently decayed fine-tuning horizons and pretrained initializations.
See [the cross-sparsity baseline](cross_sparsity_matched_learning_and_routing.md).
Harry approved both long horizons on both datasets, complete seed-43/44
replication, including the missing E8 WikiText long main grid, and rich
evaluation-only fine-tuning retention. No further pretraining LR sweep.

## Stage 1: long seed-42 pilots

E=1,4,16, both pretrained optimizers, both FT optimizers, each dataset, FT
seeds 1–3. The initial LR grid is ¼×, ½×, 1× the particular pair's existing
longest-short-horizon D1-optimal rate. Use 3,200-step trunks with separately
decayed endpoints at 60, 240, 960 (SC) or 720 (WT), 1,920, and 3,200. Select
separately at just the two new long horizons using mean final held-out D1
loss, extending the factor-two edge whenever a winner is unbracketed.
Original short LR selections and original short evidence remain authoritative;
repeated short branches are controls at exact anchor LRs, checked against the
original three independently decayed branches. Same best-fit eval sets,
train data/order, fixed eight-step warmup, final 20% decay, fresh optimizer,
65,536-token batch, and existing learning/forgetting/replay definitions.
Multi-epoch WikiText is intentional as in the E8 long pilot. New roots
`finetune_pilot_long_e{E}` keep sources and W&B identities distinct.

Initial cost per E: 72 LR/seed trunks, 360 logical endpoints (144 new long,
216 repeated short), 1,872 physical measured states before edge extensions;
one trunk is the actual long canary. Each LR/optimizer pair/dataset is a
separate three-seed GPU job, with the canary's completed seed reused. Canary
checks exact NPZ schema, 26 shared physical states and anchor short controls.

## Stage 2: pretraining and selected-LR replication

The three long-pilot coordinators must finish and pass LR selections before
this stage. A barrier records their completed states. E1/4/16: pretrain two
new seeds × both optimizers at the existing full-budget LRs, 12 new 3B-token
runs total, retaining current pretraining checkpoint policy. Verify the
actual model hashes and metadata and merge with each seed-42 manifest. Then
fine-tune each new base on both datasets, all five horizons, both optimizers,
three FT seeds. Use exact selected seed-42 D1 LRs per horizon; no new LR
search. Identical selected LRs share prefixes via decay branches where safe;
unique LR groups run only their assigned horizon(s), preserving warmup 8.
Each E receives 240 new selected endpoints; E8 gets 48 missing WikiText
long endpoints using its already pinned seeds 43/44 and existing winners.
All replica outputs use `finetune_replicated_e{E}`. Analysis joins the
appropriate original/long seed-42 root with the replica root (no duplicate
short controls); uses fixed LR selection source and no new ℓ₀ choice.

## Storage and scheduling

Current hgo personal headroom at planning: 393 GB scratch and 939 GB pool.
The conservative initial rich-evidence (uncompressed) estimate per tier is
54/59/80 GB for E1/4/16, plus edges, metadata and copy overhead. The actual
original compressed pilot sizes were 3.3/25/55 GiB. Replicated pretraining
checkpoint output is roughly 54/86/220 GiB based on the four new runs at each
E. Fine-tuning replica uncompressed upper bounds per tier are 79/87/116 GB,
with exact-prefix reuse reducing these. A full-state FT archive is infeasible
under current personal quotas. All new FT runs save rich all-token hard and
soft summaries and deterministic 8,192-token logit samples at each measured
point; model and optimizer binary states are deferred. Reserve storage by
wave, and share reservations across coordinators per account. Recheck actual
quotas after completed waves, including pretraining, and diagnose any
capacity blockers before further submission. Keep Harry E1/E4 and E8; seek
Nazar's coordination/normal-priority capacity for E16 (already on his
account). Do not launch duplicate work. W&B, checkpoint registry, reports and
hourly monitoring continue through successor stages.

## Launch (2026-11-29 12:35 Eastern)

Implementation pinned at `45d882a`, 70 targeted regression tests passed and
independent review passed. Hgo coordinators E1 30965956 and E4 30965957
submitted to mit_preemptable CPU (2 CPU, 8 GB, 48h, requeue); actual GPU
children are B200 with job-specific logs and normal/preemptable partitions.
Work roots `/home/hgo/jobs/sparsity-continuation-20261129/e{E}-long`.
Nazar acknowledged the E16 allocation request; launch confirmation pending
via message `M-20261129-173434-harry`. Replica submissions remain gated
on the completed long pilots. Hourly monitor resumed.

## E16 fallback ownership (2026-11-29 14:38 Eastern)

Nazar acknowledged both launch requests without claiming E16 while his
GH130 work is active. Harry's previous unclaimed-E16 allocation preference
authorizes queueing under hgo after E1/E4 at lower priority. The outstanding
request was explicitly withdrawn through message M-20261129-193626-harry,
read by the counterpart agent; no Nazar E16 continuation work directory or
job exists. Hgo will reuse the two actual Nazar seed-42 model pins read-only
(no checkpoint copying), use its own verified D0/D1 and training files, and
save new E16 long-pilot evidence under HARRY_SCRATCH. All seven SC and three
WT input hashes match the original E16 configuration; verify again before
launch. New base-seed replication allocation remains subject to actual
capacity after the global long-pilot barrier. No pretraining LR retune.

E16 fallback coordinator **30977722** submitted 14:40 Eastern at reviewed
pin `445d626`, with hgo output ownership. E1/E4 remain active at pin
`518a423` after canary diagnostics.

## Stage 2 storage fallback prepared (2026-11-30)

The approved long pilots still run; **no stage-two jobs or new cluster
directories have been created**. With approximately 356 GB scratch and 903 GB
pool headroom on hgo before the remaining pilot waves, putting all new
pretraining and rich FT evidence on scratch risks exhaustion. The
storage-only fallback keeps E1/E8 new output on scratch and places E4/E16 new
output directly under the canonical
`/orcd/pool/006/hgo/nanochat-optimizer-mismatch/results` root. The estimate
for the two pool-direct tiers, including conservative pretraining margin and
FT evidence, is about 597 GB; E1/E8 scratch output is about 171 GB, with
approximately 102 GB of pool mirrors. These estimates are planning bounds;
refresh quotas and shared reservations after the pilots before accepting each
wave. Reuse Nazar's E16 ownership only if independently claimed/confirmed.

For pool-direct work, prepare three **new directory symlinks only** in the
canonical pool results root (`base_data_fineweb_edu_100b`, `heldout`,
`finetune_data`) pointing to the existing frozen Harry scratch inputs. Check
that the paths are absent, do not replace files, and verify all existing input
hashes and checkpoint pins. The new continuation option `--pool-output`
requires the canonical pool root, exact symlinks, and replicate mode. Actual
original seed-42 sources and long-pilot roots remain authoritative;
pretraining still checks the 101 frozen shards and D0 before each start.
After each new base completes, compare its recorded data and tokenizer
identity with the pinned same-optimizer seed-42 configuration.

Pool-direct runs store model/optimizer checkpoints and FT rich evidence
once in pool; they skip self-mirroring. Reservations charge the actual tier
and retain both ledger keys, including zero scratch for the pool-only stage.
The registry recognizes authoritative pool-only outputs; the coordinator
and monitor retain the actual recorded output root. Collision checks
reject an existing new replica root or seed-43/44 run in either pool or
scratch before a fresh stage-two launch. These are operational path
changes, not changes to training, data, LRs, seeds, schedules, or
evaluation retention. All 110 targeted tests passed, with independent
review and live verification of canonical paths and original data/tokenizer
identities. Input symlinks and quota measurements remain launch-time checks.
