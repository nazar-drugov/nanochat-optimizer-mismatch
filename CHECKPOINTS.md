# Experiment and checkpoint registry

This is the canonical cross-author path map for the optimizer-mismatch study. It supersedes the historical path examples in `STORAGE_PATHS.md` for completed experimental outputs. The cluster is the source of the actual files; the checked-in CSV registry is a snapshot of their paths, not a copy of the model weights.

- [Run registry](results/checkpoint_registry/runs.csv): full run name and absolute directory, owner, stage, scientific validity/status, base identity, hyperparameters and paths where available.
- [Checkpoint registry](results/checkpoint_registry/checkpoints.csv): actual checkpoint step and file paths. Includes model weights, optimizer state, metadata, routing probes and evaluation snapshots as applicable.
- [W&B project](https://wandb.ai/hgo-mit/nanochat): organized pretraining and fine-tuning histories. Tracking records are not model checkpoints.

**Inventory snapshot: 2026-12-04, 05:32:24 Eastern.** 5,550 run/reference records:
5,351 fine-tuning branch or archived directories, 103 scientific pretraining
runs, 15 verification runs and 81 shared base-evaluation references. The
checkpoint table has 57,800 step records: 326 model-weight checkpoints,
57,389 fine-tuning evaluation snapshots, 81 shared base-evaluation references
and four model-related-only routing steps. Every key from the previous
snapshot was retained, with no duplicated run or checkpoint keys. This
snapshot includes all 1,590 completed long-pilot branch records, all 12 new
pretraining replicas, and 607 completed selected-LR replication FT branches
(E1 183, E4 180, E8 48, E16 196 including 60 Nazar-owned WikiText s44).
All four StarCoderData cohorts and E8 WikiText are fully replicated. The
Nazar E16 handoff is completely verified, while HGO WT replication continues.

**New sparsities:** E1, E4 and E16 seed-42 3B bases are pinned in the checked-in
[E1 manifest](results/e1/base_manifest.json),
[E4 manifest](results/e4/base_manifest.json) and
[E16 manifest](results/e16/base_manifest.json). The logical Muon bases reuse
physical 3B transfer-center checkpoints; the AdamW bases have newly trained
weights. Fine-tuning pilot roots are `finetune_pilot_e1` and
`finetune_pilot_e4` under `HARRY_SCRATCH`, and `finetune_pilot_e16` under
`NAZAR_PUBLIC`. This snapshot includes 405 completed E1 branches, 414
completed E4 branches and 414 completed E16 branches, all W&B verified.
New fine-tuning NPZs contain rich intermediate evaluation evidence; binary
FT states are deferred. The 13 reused E16 pretraining dirs stay attributed
to Harry, with symlink aliases excluded from Nazar's inventory. All new E16
transfer and final AdamW base runs are complete on Nazar's account. See the
[pretraining milestone](reports/sparsity_pretraining_complete.md) and
[E16 completed pilot](reports/sparsity_e16_finetune_pilot_complete.md).

**Nazar's independent E8 pilot:** `NAZAR_PUBLIC/base_checkpoints/` contains
two completed smoke runs, ten completed sweep runs, two completed AdamW
transfer runs and two interrupted transfer run directories. The latter are
marked incomplete because no result file exists. The E8 workflow was
cancelled; the original E8 results remain the agreed reference. Public run
keys begin `ndrugov:public:`, preserving distinct provenance. See
[the E8 pilot investigation](reports/nazar_e8_sparsity_pilot.md).

| Owner / fine-tuning stage | Completed branches | Incomplete |
|---|---:|---:|
| Harry, clean original pilot | 468 | 0 |
| Harry, clean main | 234 | 0 |
| Harry, clean long StarCoderData | 240 | 0 |
| Harry, clean long StarCoderData main grid (seeds 43/44) | 120 | 0 |
| Harry, clean long WikiText | 315 | 0 |
| Harry, replay-bug original archive | 126 | 0 |
| Harry, replay-bug long archive | 1 | 4 |
| Harry, incompatible contiguous archive | 54 | 3 |
| Nazar, pre-fix seed-42 archive | 288 | 0 |
| Nazar, clean unbranched WikiText main | 24 | 0 |

### Active long-horizon continuation

All three continuation roots are under `HARRY_SCRATCH`; E16 reuses the
original read-only Nazar seed-42 base pins. The snapshot also includes
in-progress branches and explicitly marked interrupted attempts, which are
not scientific endpoints. New FT states remain evaluation-only under the
approved retention policy.

| Stage | Saved complete branches | Incomplete valid branches | Interrupted archived branches |
|---|---:|---:|---:|
| `finetune_pilot_long_e1` | 304 | 6 | 5 |
| `finetune_pilot_long_e4` | 423 | 12 | 0 |
| `finetune_pilot_long_e16` | 96 | 24 | 0 |

E1 and E4 StarCoderData long LR selections are finalized. WikiText
and E16 are still running; a future complete branch may not be present
in this timestamped inventory. Saved completion and W&B online verification
are checked separately.

## Root directories

| Alias | Absolute ORCD path |
|---|---|
| `HARRY_SCRATCH` | `/orcd/scratch/orcd/014/hgo/public/nanochat-optimizer-mismatch` |
| `HARRY_POOL` | `/orcd/pool/006/hgo/nanochat-optimizer-mismatch/results` |
| `NAZAR_PUBLIC` | `/orcd/scratch/orcd/010/ndrugov/public/nanochat-optimizer-mismatch` |
| `NAZAR_FT` | `/orcd/scratch/orcd/010/ndrugov/finetune_pilot` |
| `NAZAR_LEGACY` | `/orcd/scratch/orcd/010/ndrugov/nanochat-optimizer-mismatch` |

`HARRY_POOL` holds copied small result files and fine-tuning evaluation arrays when present. It is **not** guaranteed to hold model weights. The actual path columns in the registry identify what is present. Scratch and pool are not backups.

## Scientific pretraining model weights (Harry)

The six main bases were pretrained at E=8 on 3B tokens; their final model checkpoint is at step 11,445. Each row below is `HARRY_SCRATCH/base_checkpoints/<run name>/` followed by the model filename. These are the pinned bases used in the E=8 fine-tuning runs.

| Run name | Model checkpoints saved | Final weights |
|---|---:|---|
| `e8-main-adamw-s42` | 8 | `model_011445.pt` |
| `e8-main-adamw-s43` | 8 | `model_011445.pt` |
| `e8-main-adamw-s44` | 8 | `model_011445.pt` |
| `e8-main-muon-s42` | 8 | `model_011445.pt` |
| `e8-main-muon-s43` | 8 | `model_011445.pt` |
| `e8-main-muon-s44` | 8 | `model_011445.pt` |

All base runs use the same sequence of checkpoint steps: 1,526, 3,052, 4,578, 6,104, 7,630, 9,156, 10,682, 11,445. E.g. the final AdamW seed-42 model is:

```text
/orcd/scratch/orcd/014/hgo/public/nanochat-optimizer-mismatch/base_checkpoints/e8-main-adamw-s42/model_011445.pt
```

The other scientific pretraining runs use the same directory naming convention:

| Stage | Run names | Saved model filename at final step |
|---|---|---|
| AdamW 0.5B LR sweep | `e8-sweep-adamw-lr0.00025-s42`, `e8-sweep-adamw-lr0.0005-s42`, `e8-sweep-adamw-lr0.001-s42`, `e8-sweep-adamw-lr0.002-s42`, `e8-sweep-adamw-lr0.004-s42` | `model_001907.pt` |
| Muon 0.5B LR sweep | `e8-sweep-muon-lr0.0005-s42`, `e8-sweep-muon-lr0.001-s42`, `e8-sweep-muon-lr0.002-s42`, `e8-sweep-muon-lr0.004-s42`, `e8-sweep-muon-lr0.008-s42` | `model_001907.pt` |
| AdamW 3B transfer check | `e8-xfer-adamw-lr0.000326-s42`, `e8-xfer-adamw-lr0.000651-s42`, `e8-xfer-adamw-lr0.0013-s42`, `e8-xfer-adamw-lr0.0026-s42`, `e8-xfer-adamw-lr0.00521-s42` | `model_011445.pt` |
| Muon 3B transfer check | `e8-xfer-muon-lr0.000444-s42`, `e8-xfer-muon-lr0.00177-s42` | `model_011445.pt` |

The superseded AdamW seed-42 base at LR 6.51e-4 (`e8-xfer-adamw-lr0.000651-s42`) retains eight model checkpoints and is a valid transfer-check run, **not** a fine-tuning base.

## Scientific fine-tuning runs and evaluation checkpoints

Modern fine-tuning cells initialize from the respective final base models (E=8 runs above; new sparsities use the pinned manifests). Their directory convention is:

```text
<stage root>/<base run>/<dataset>/<ft optimizer>-lr<LR tag>-s<FT seed>-T<length>/
```

An unbranched standalone run may omit `-T<length>`; the exact run name and length are in the registry, never inferred solely from a rounded LR tag. Every completed length branch contains `config.json`, `result.json`, `metrics.jsonl`, `metrics.parquet`, and `ckpt_<step:06d>.npz` per measured step. **The historical E8 NPZ files are evaluation checkpoints, not fine-tuned model weights.** They contain document loss sums, route flip counts, and the D0 route assignments needed for replay/analysis. Historical E8 driver runs did not save fine-tuned weights. Future retention-aware runs may also contain `model_<step:06d>.pt`, `optim_<step:06d>_rank0.pt`, and `meta_<step:06d>.json`, with D1 route IDs in the new evaluation NPZs; the actual files present, not the naming convention, determine each inventory entry. See the [storage estimate](reports/finetune_checkpoint_storage_plan.md) before enabling any large binary-state retention policy. Shared base evaluation artifacts live beside the fine-tuning cells at `<stage root>/<base run>/<dataset>/base/`.

| Account | Stage root | Scientific status |
|---|---|---|
| Harry | `HARRY_SCRATCH/finetune_pilot` | Clean seed-42 LR sweeps and selected original pilot lengths |
| Harry | `HARRY_SCRATCH/finetune_main` | Clean seed-43/44 selected-LR main grid (both datasets, excluding Nazar's standalone 720-step WikiText runs) |
| Harry | `HARRY_SCRATCH/finetune_pilot_long` | Clean seed-42 StarCoderData extension, including repeat short branches |
| Harry | `HARRY_SCRATCH/finetune_main_long` | Clean StarCoderData long main grid on seeds 43/44, with repeat short branches for validation |
| Harry | `HARRY_SCRATCH/finetune_pilot_long_wikitext103` | Clean seed-42 WikiText extension; snapshot includes finalized and partial current runs |
| Harry | `HARRY_SCRATCH/finetune_pilot_v1_replaybug` | Archived pre-fix results; longer-than-60 branches invalid, 60-step branches unaffected but superseded |
| Harry | `HARRY_SCRATCH/finetune_pilot_long_v1_replaybug` | Archived pre-fix long-pilot attempts |
| Harry | `HARRY_SCRATCH/finetune_pilot_v0_contiguous_eval` | Archived, incompatible evaluation packing; never mix with best-fit results |
| Nazar | `NAZAR_PUBLIC` | `/orcd/scratch/orcd/010/ndrugov/public/nanochat-optimizer-mismatch` |
| `NAZAR_FT` | Mixed: seed-42 pre-fix archived cells; seed-43/44 standalone 720-step WikiText cells are valid main results |

Example clean branch from Harry (AdamW base, WikiText, AdamW fine-tuning, FT seed 1, 720 steps):

```text
/orcd/scratch/orcd/014/hgo/public/nanochat-optimizer-mismatch/finetune_pilot/e8-main-adamw-s42/wikitext103/adamw-lr0.000655-s1-T720/ckpt_000720.npz
```

Use the registry's owner/stage/run-directory fields, not just the basename, to disambiguate clean, rerun and archived experiments. Nazar's analysis staging symlinks are aliases, not distinct experiments, and are excluded from the inventory.

## Nazar's earlier verification models

The following actual model-weight directories also exist and are tracked separately as **verification only**, not scientific E=8 results:

| Root relative to `NAZAR_LEGACY` | Run names | Model steps |
|---|---|---|
| `base_checkpoints/` | `smoke-adamw-moe-01`, `smoke-muon-moe-01` | 2, 4 |
| `base_checkpoints/` | `verify-moe-stats-29395802` | 1, 2 |
| `chatsft_checkpoints/` | `smoke-adamw-moe-01-step000004-sft-adamw`, `smoke-adamw-moe-01-step000004-sft-muon`, `smoke-muon-moe-01-step000004-sft-adamw`, `smoke-muon-moe-01-step000004-sft-muon` | 1, 2 |

Nazar's public study project directory holds the independently retuned E8 pilot, including new scientific pretraining checkpoints. The registry records the public runs separately from the earlier verification models.

Inventory scope: the documented Harry and Nazar project roots above are readable from hgo. ORCD denies listing of Nazar's entire scratch home, so additional private or undisclosed output locations cannot be discovered from Harry's account. Ask Nazar to provide any new shared root and add it to the inventory if needed; do not assume that an inaccessible path is empty.

## Maintenance

Refresh the registry after significant experiment batches or whenever run locations change. Use the repository's read-only inventory generator on a host which mounts both ORCD scratch roots, then copy the generated CSVs into `results/checkpoint_registry/` and commit alongside the milestone log. Never assume an absent checkpoint exists from a naming pattern; never delete or move checkpoints just to tidy the registry.

On ORCD, use the project Python environment:

```bash
.venv/bin/python -m scripts.build_checkpoint_registry --out ~/jobs/checkpoint-registry
```

Then copy the two CSVs to the local tracked `results/checkpoint_registry/`. The generator records pool mirrors separately, scopes Nazar's public run keys to distinguish independent experiments, excludes symlink directory aliases, and never loads model weights or the large checkpoint metadata. It now recognizes actual FT model, optimizer and metadata files in addition to evaluation NPZs; the `has_model_weights` and `has_optimizer_state` columns denote artifact presence rather than checkpoint completeness or exact resumability. Shared-prefix hard links appear as distinct logical branch records, not distinct physical stored states. Retained partial attempts under `.interrupted/` are marked `interrupted_archive` and excluded from scientific analysis. If primary and pool config attempt IDs differ or cannot be matched, pool paths are reported separately without merging them into current checkpoint paths. The inventory relies on recorded base-model paths and hashes in small run-level records, and does not verify the checkpoint hashes themselves. For Nazar's public pilot, missing recorded base paths are left unresolved to keep independent E8 identities distinct. Newly generated jobs mirror evaluation sets, arrays and metadata, not full model/optimizer tensors. If any required root is absent or inaccessible, the generator reports a warning; resolve or explicitly document it before treating the snapshot as complete.
