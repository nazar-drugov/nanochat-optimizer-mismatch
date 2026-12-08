## Commit 1: Use full causal attention by default

- Changed `GPTConfig.window_pattern` default from `"SSSL"` to `"L"`.
- Changed the `--window-pattern` default in `scripts/base_train.py` from `"SSSL"` to `"L"`.

## Commit 2: Remove token smear and backout

- Removed `smear_gate` and `smear_lambda`.
- Removed smear initialization and forward-pass logic.
- Removed smear-specific KV-cache state from `engine.py`.
- Removed `backout_lambda`.
- Removed backout initialization, intermediate-layer caching, and residual subtraction.
- Updated parameter counting and optimizer grouping.
- Removed the now-unused `n_layer` variable from `GPT.forward()`.

## Commit 3: Remove value embeddings

- Removed `has_ve()`, `value_embeds`, `ve_gate_channels`, and `ve_gate`.
- Removed value-embedding and gate initialization.
- Removed value embeddings from attention and block forward methods.
- Removed value embeddings from dtype conversion, parameter counting, and optimizer grouping.
- Updated the related optimizer comment.
- Left the unrelated contraction-matching regex in `tokenizer.py` unchanged.

## Commit 4: Restore standard residual connections

- Removed learnable per-layer `resid_lambdas`.
- Removed learnable input-mixing `x0_lambdas`.
- Removed their custom initialization.
- Removed the initial-embedding skip path.
- Restored residual behavior through `Block` only.
- Removed residual scalars from parameter counting and optimizer groups.
- Removed the `scalar_lr` optimizer argument and `--scalar-lr` training option.
- Removed obsolete checkpoint patching for these parameters.
- Verified construction, forward/backward, optimizer setup, and strict state-dict loading.
- Full tests: 43 passed, 14 skipped; only the unrelated macOS memory-limit test failed.

## Commit 5: Remove sliding-window attention

- Removed `window_pattern` from `GPTConfig` and training arguments.
- Removed `_compute_window_sizes()` and `self.window_sizes`.
- Removed `window_size` arguments from attention and block methods.
- Made training and cached inference always use full attention with `window_size=(-1, 0)`.
- Simplified training, prefill, decode, and KV-cache calculations for full attention.
- Removed obsolete checkpoint compatibility patching.
- Removed remaining references from SFT metadata, inference output, and CPU training scripts.
- Focused tests: 13 passed, 14 skipped.

## Commit 6: Remove additional query-key scaling

- Removed the manual `1.2` multiplication applied to queries and keys.
- Kept QK normalization unchanged.
- This removes arbitrary attention sharpening while preserving the stability benefit of QK normalization.

## Commit 7: Remove logit soft-capping

- Removed the fixed `softcap = 15` value.
- Removed the `tanh` transformation that constrained logits to `[-15, 15]`.
- Kept logits converted to FP32 before cross-entropy computation.
- This restores standard language-model logits and avoids modifying gradients during dense-versus-MoE comparisons.

## Commit 8: Add dense-model regression tests

- Added forward and backward-pass coverage for the simplified dense GPT.
- Verified that optimizer groups contain every model parameter exactly once.
- Added strict state-dict round-trip coverage.
- Verified that training and KV-cache inference always request full causal attention.
- Added checks for training, prefill, decode, and KV-cache cost calculations.
- Combined focused tests: 18 passed, 14 skipped.

## Commit 9: Remove FP8 training

- Removed the `--fp8` and `--fp8-recipe` pretraining arguments.
- Removed FP8 linear-layer conversion and filtering from `scripts/base_train.py`.
- Removed the `disable_fp8()` evaluation context manager and now run validation, CORE evaluation, and sampling directly in the configured compute dtype.
- Removed the `--fp8` option from `runs/speedrun.sh`.
- Deleted the now-unused `nanochat/fp8.py` implementation.
- Kept Flash Attention's FP8 compatibility comment because it describes the external attention kernel rather than FP8 model training.
- Python and shell syntax checks passed.
- Combined focused tests: 18 passed, 14 skipped.

## Commit 10: Add dense and top-1 MoE feed-forward variants

- Added `ffn_type` and `n_experts` to `GPTConfig`, defaulting to `"dense"` and four experts.
- Added `MoEMLP` with a bias-free FP32 router and top-1 token-choice routing.
- Kept every expert architecturally identical to `DenseMLP`: `n_embd -> 4 * n_embd -> n_embd` with ReLU-squared activation.
- Routed every token without a capacity limit or token dropping, and multiplied each selected expert output by its routing probability.
- Kept the MoE free of shared experts and auxiliary routing losses.
- Updated `Block` to select `DenseMLP` or `MoEMLP` from `ffn_type` while leaving attention, normalization, and residual logic unchanged.
- Split initialization into independent shared, feed-forward, and router random-number streams.
- Initialized dense and expert matrices with the same rules: `c_fc` uses the existing 0.4-scaled uniform initialization and `c_proj` starts at zero.
- Initialized router matrices with a small 0.1-scaled uniform distribution to break top-1 routing ties while keeping initial probabilities near uniform.
- Added tests for feed-forward selection, MoE forward/backward behavior, complete top-1 token routing, routing-probability scaling, FP32 router computation, full causal attention, and bit-identical shared dense/MoE initialization.
- Focused GPT tests: 11 passed.

## Commit 11: Add AdamW and Muon training options

- Added a choice between AdamW and Muon training.
- AdamW mode uses AdamW for every model parameter.
- Muon mode uses Muon for attention and feed-forward matrices. Embeddings, the language-model head, and MoE routers still use AdamW.
- Kept MoE router parameters out of the Muon parameter groups.
- Added separate learning rates for AdamW matrices, Muon matrices, and MoE routers.
- Made the AdamW beta values and epsilon configurable.
- Made the Muon beta2 value and Newton-Schulz step count configurable.
- Added checks that every model parameter belongs to exactly one optimizer group.
- Added training arguments for the optimizer, feed-forward type, and number of experts.
- Updated SFT and RL to use the renamed Muon learning-rate argument.
- Added `ffn_type` and `n_experts` to SFT checkpoint metadata.
- Added optimizer-group tests for dense and MoE models with both optimizer choices.
- Focused GPT tests: 14 passed.
- One forward, backward, and optimizer step passed for dense and MoE models with both AdamW and Muon.

## Commit 12: Use the distributed optimizer for AdamW and Muon

- Renamed `MuonAdamW` to `DistributedOptimizer` because the class handles both AdamW and Muon parameter groups.
- Changed `GPT.setup_optimizer()` to always create `DistributedOptimizer`.
- In AdamW mode, every parameter group uses the AdamW update. No Muon update is run.
- In Muon mode, attention and feed-forward matrices use Muon. Embeddings, the language-model head, and MoE routers use AdamW.
- This keeps AdamW training safe across multiple GPUs. nanoChat does not wrap the model in PyTorch DDP, so the optimizer must synchronize gradients between ranks.
- Kept the single-GPU path unchanged: distributed communication is skipped when only one rank is active.
- Updated imports, optimizer tests, the SFT comment, README, and the change plan to use the new class name.
- Focused tests: 14 passed and 4 GPU-only optimizer tests were skipped on the test machine.
- Python syntax and diff checks passed.
- A true multi-GPU synchronization test is still needed.

## Commit 13: Restore original Muon

- Replaced Polar Express with the original fixed-coefficient Newton-Schulz iteration.
- Removed MuonEq row equilibration, Muon+ renormalization, NorMuon second-moment scaling, and cautious weight decay from Muon updates.
- Kept Nesterov momentum, five configurable Newton-Schulz steps, original aspect-ratio learning-rate scaling, and BF16 orthogonalization.
- Removed the obsolete Muon beta2 argument and second-moment optimizer state.
- Kept the existing distributed reduce-scatter, sharded momentum state, and all-gather path.
- Added single-rank parity tests against `torch.optim.Muon` for wide and tall matrices across multiple momentum values.
- Added a two-rank CUDA parity test with different local gradients and a parameter count that is not divisible by the world size.
- Focused GPT tests: 14 passed.
- Optimizer tests: 7 skipped because CUDA was unavailable; the new two-rank test requires at least two CUDA devices.
- A direct CPU parity check differed from `torch.optim.Muon` by at most `4.1e-4` after one step.

## Commit 14: Add configurable and checked training seeds

- Added a `--seed` option to `scripts/base_train.py`.
- The default seed is `42`.
- The training script now uses this seed for the shared PyTorch random state.
- The training script also passes this seed directly to model initialization.
- The seed is saved in the checkpoint settings with the other training options.
- Added tests that create two models with the same seed and check that every parameter is identical.
- Added tests that create two models with different seeds and check that their parameters are different.
- Ran these tests for both dense and MoE models.
- Kept the existing test that checks that dense and MoE models have identical shared weights when they use the same seed.
- Added a check when training resumes from a checkpoint.
- Training continues when the requested seed matches the seed stored in the checkpoint.
- Training stops with a clear error when the two seeds do not match.
- Older checkpoints may not contain a saved seed. These checkpoints show a warning and continue loading.
- Added tests for matching, mismatched, and missing checkpoint seeds.
- Focused tests: 21 passed.
- Python syntax and diff checks passed.

## Commit 15: Use one safe name for W&B and checkpoints

- Added automatic experiment names for pretraining runs.
- Automatic names include the model depth, feed-forward type, optimizer, seed, and the main optimizer settings.
- MoE names also include the number of experts and the router learning rate.
- AdamW names include matrix weight decay.
- Muon names include the number of Newton-Schulz steps.
- The same experiment name is now used for the W&B run and the checkpoint directory.
- A custom `--run` value replaces the automatic name in both places.
- W&B logging now starts by default on the main process.
- Other distributed ranks continue to use the no-op W&B logger.
- The resolved experiment name is included in the W&B configuration and checkpoint settings.
- Added validation for custom run names before creating the checkpoint directory.
- Empty names, whitespace-only names, `/`, `\\`, `.`, and `..` are rejected.
- Added tests for accepted and rejected custom names.
- Focused tests: 29 passed.
- Python syntax and diff checks passed.

## Commit 16: Use fixed token and batch budgets for pretraining

- Removed FLOP-based and parameter-count-based training budgets from `scripts/base_train.py`.
- Replaced the old training-horizon options with required `--train-tokens` and `--total-batch-size` values.
- Training now stops after the requested number of tokens.
- The token budget must be positive and divisible by the total batch size.
- Removed automatic batch-size selection.
- Removed automatic learning-rate scaling based on batch size.
- Removed automatic AdamW weight-decay scaling based on model size.
- The optimizer now receives the learning rates and weight decay supplied by the user without hidden scaling.
- Original Muon matrices continue to use no weight decay.
- Removed FLOP and MFU values from pretraining output and W&B logs.
- Added `tokens_seen` to validation, CORE, and training logs.
- Kept wall-clock time, step time, tokens per second, and peak memory reporting.
- Added the token budget and total batch size to automatic experiment names.
- Added experiment-name tests for the training budget.
- Updated the main pretraining examples and launch scripts to use explicit token and batch budgets.
- Focused tests: 31 passed and 7 CUDA-only tests were skipped.
- Python syntax, command-line help, and diff checks passed.

## SwiGLU MoE experts, routing losses, and training diagnostics

- Replaced the MoE experts' ReLU-squared MLPs with SwiGLU MLPs using three bias-free `Linear` projections: up, gate, and down. The hidden width is three times the model width.
- Added explicit fan-in-scaled truncated-normal initialization for the three SwiGLU matrices in `GPT.init_weights()`; dense-model initialization remains separate.
- `MoEMLP.forward()` now returns its expert output, Switch-style balance and z-losses, and detached routing statistics for every MoE call.
- MoE scalar training losses always include the mean layer balance loss at weight 0.01 and mean layer z-loss at weight 0.001. Dense losses and per-token cross-entropy requests keep their existing behavior.
- `base_train.py` logs cross-entropy, balance, z, total loss, and per-layer routing statistics without an auxiliary-loss CLI switch.
- Every 100 training steps, `base_train.py` also logs each expert's gradient norm after accumulation and unscaling, before the optimizer step. Distributed logs report the RMS local norm across ranks.
- Focused model and experiment-name tests passed. Compiled GPU throughput remains unverified.

## Fixed-probe routing stability at pretraining checkpoints

- Added `nanochat/routing_probe.py` to run a saved token batch through the full, uncompiled MoE model. Temporary hooks capture each layer's actual router logits and record one top-1 expert ID for every batch and sequence position. The helper removes its hooks and restores the model's training mode, including if the forward pass fails.
- Added per-layer change rates: for each layer, divide the number of probe positions whose selected expert differs from the preceding snapshot by the number of probe positions. The first snapshot is a baseline and has no change rate.
- Store `routing_<step>.pt` beside each MoE pretraining checkpoint with the checkpoint step, fixed probe token IDs, and per-layer choices. Snapshot comparison rejects changed probe inputs or mismatched choice shapes, and saving refuses to overwrite an existing snapshot.
- Rank 0 selects one validation batch for a new run, runs the probe at each checkpoint, and logs the per-layer change rates to W&B. On resume it reloads the saved inputs and choices for the requested checkpoint; a missing snapshot fails explicitly instead of silently selecting a new batch. Resuming from the final step does not rewrite its checkpoint or snapshot.
- Added focused tests for capture shape and expert range, evaluation and training mode restoration, hook cleanup after failure, per-layer rates, snapshot round trips, changed-probe rejection, and dense-model rejection. The routing-probe and GPT suites passed: 25 tests.
- `--save-every=-1` creates only a final baseline. A positive checkpoint interval is required for a pretraining stability time series. Full training and distributed probe execution remain unverified.

## Pretraining readiness (2026-11-23)

Decisions and the learning-rate sweep protocol are in `PRETRAINING_PROTOCOL.md`.

- **Router optimizer:** `--router-optimizer same|adamw|muon`, default `same`, so routers use the run's matrix optimizer as the spec decides. The router LR defaults to that optimizer's matrix LR. The hidden 1/√(d/768) scaling now applies only to the embedding and lm_head groups.
- **Muon variants:** `moonlight` (default; renamed from `plain` after the first version of this entry: Moonlight 0.2·√max(m,n) update scaling plus decoupled weight decay) and `keller` (the previous original-Muon scaling). Weight decay applies in both. Muon momentum is constant 0.95 by default; nanochat's schedule is available with `--muon-momentum-schedule nanochat`.
- **Gradient clipping:** global-norm clipping (`--grad-clip`, default 1.0) on the reduced gradient, correct across ranks. The pre-clip norm and clip coefficient are logged.
- **Bug fix:** the optimizer waited on `Work.get_future()`, which gloo lacks, and gloo re-copies reduce-scatter outputs on every `wait()`. It now waits on work handles once, so the multi-rank path runs on CPU and clipping is not undone on sharded tensors.
- **Load balancing:** `--balancer aux|bias|none` with configurable `--balance-coef`, `--z-coef` and `--bias-update-rate`. The bias changes selection only, never the gate value. Bias updates use step loads summed over micro-batches and ranks.
- **MoE layers:** `--moe-layers all|every:K|i,j,...`. Non-MoE layers in an MoE model, and the new `--ffn-type swiglu`, use a dense SwiGLU MLP identical to one expert.
- **Analysis hooks:** `GPT.forward(forced_routes=..., routing_capture=...)` for route replay and capture of router inputs, logits and the routes actually used. `routing_probe` now records the routes actually used, including the bias.
- **Data:** a dataset registry with FineWeb-Edu-100B as the default. `--dataset`/`--data-dir` reach the loader, which also gains seeded shuffling with exact resume. `scripts/make_heldout.py` builds a MinHash-deduplicated held-out D0.
- **Tokenizer:** `--tokenizer gpt2|nanochat`, default `gpt2`, recorded in checkpoints and used on reload. The engine tolerates tokenizers without chat tokens, and pretraining samples use the BOS id.
- **Schedule:** `--warmup-tokens` (default 130M) and `--warmdown-ratio 0.2` decaying to 0. The default batch is 256K tokens. Runs whose warmup plus decay exceed the run are rejected.
- **Records:** `config.json` (and `config_resume_<step>.json`) contain every argument, the model config, parameter counts under each convention, every optimizer group, data and tokenizer identity, git commit and dirty state, and hardware. Checkpoints store cumulative expert counts and per-rank data fingerprints.
- **Tests:** 200 passed and 18 CUDA-only tests skipped (`uv run --group dev python -m pytest -q`). They include spec §8 tests 1–7, optimizer parity with `torch.optim.Muon`, a two-rank gloo test, and end-to-end CPU runs of `base_train.py`. Those runs show that AdamW and Muon cells see identical data and that resuming is bit-exact. The only failure is the known macOS `test_execution.py::test_memory_limit`.
- **Not yet verified:** CUDA throughput, the two-GPU NCCL path and the CUDA-only optimizer tests. They need the cluster.
- **Parked:** the fine-tuning data scripts, the LM fine-tuning script and the evaluation pipeline. `chat_sft.py` and `base_eval.py` were not updated for GPT-2 checkpoints.

## Data preparation and a launcher for the cluster (2026-11-23)

This entry covers the work done after the "Pretraining readiness" commit (`0ed4cd4`). The main goal was to get the training data ready on the cluster and to make sure every training run measures its results on the same, unchanging held-out data. Some terms used below:

- **D0** is a small held-out set of text (about 2 million tokens) that training never sees. We use it to measure how good each model is. "Bits per byte" (bpb) is the score; lower is better.
- **Shards** are the pieces the training text is split into. Each one is a `.parquet` file of about 94 MB.
- **Pool** and **scratch** are two storage areas on the cluster. Pool is for keeping big datasets between jobs. Scratch is fast storage for files that running jobs read and write. Neither is backed up.
- **SHA-256** is a short "fingerprint" of a file. If even one byte of the file changes, the fingerprint changes, so we can tell when a file was modified.

### The data is now downloaded and D0 is built

- Downloaded 100 FineWeb-Edu training shards (`shard_00000` to `shard_00099`) plus the validation shard (`shard_01822`). They total about 9.5 GB. One copy is in pool and one is in scratch.
- The GPT-2 tokenizer is cached in `~/.cache/nanochat/tiktoken_cache/`, so jobs without internet can still use it.
- Built D0 from the validation shard. D0 has 1,881 documents and 2,000,142 GPT-2 tokens.
- While building D0, every candidate document was compared with all 100 training shards to find near-copies. 136 candidates were found to be near-copies of training text and were thrown out. This keeps D0 fair: the model is not tested on text it has already seen. The full list is saved in `d0_report.json`.
- Both D0 files live in `/home/ndrugov/orcd/scratch/public/nanochat-optimizer-mismatch/heldout/fineweb-edu-100b/`.

### A saved "snapshot" of the data (`data_manifests/fineweb_edu_100_v1/`)

This folder is a written record of exactly which files we used. The launcher checks the files against it before every training start and resume (see "A single script" below), and anyone can repeat the check by hand. It contains:

- `shards.sha256`: the fingerprint of each of the 101 shard files.
- `shard_sizes.tsv`: the size in bytes of each shard file.
- `heldout.sha256`: the fingerprints of `d0.parquet` and `d0_report.json`.
- `README.md`: explains what the snapshot covers and gives the exact commands for checking the files. It also says that if the shards ever change, a new D0 and a new snapshot version must be made. The fingerprints detect changes, but they do not stop anyone from making them.

### Training can now be told to use D0 (`scripts/base_train.py`)

- Added a `--val-data-dir` option. It points to a folder that holds exactly one parquet file, and training uses that file for its validation scores. Without the option, training works as before and uses the last shard of the training folder.
- The training script reads the validation file, computes its SHA-256, prints it, and saves it (with the file path and folder) in `config.json`, in each checkpoint's metadata, and in the run record.
- When a run is resumed from a checkpoint, the script compares the current validation file with the one saved in the checkpoint. If the file or its fingerprint differs, it stops with a clear error instead of silently scoring against different data. It also refuses to resume with `--val-data-dir` if the checkpoint has no saved fingerprint.
- Added a check on `--eval-tokens`. It must now be a multiple of (per-GPU batch size x sequence length x number of GPUs). Before, a badly chosen value could silently cause fewer tokens to be scored than requested. The study's value, 1,048,576, passes this check.

### A single script to prepare data and start runs (`runs/pretrain_study.sh`)

This is a new script with several modes. The first lines of the file explain how to use it:

- `paths` prints where everything lives.
- `download` fetches the shards into pool. It needs internet.
- `stage` copies the shards from pool to scratch.
- `heldout` builds D0 (this is heavy on the CPU).
- `dry-run` prints the full training command without starting anything, so you can check it first.
- `train` starts a training run on the GPUs.

Download, stage and heldout are one-time setup steps. `train` never downloads anything. It always reads the scratch copy, and it always passes D0 to the training script. Safety checks in `train`:

- It stops if the shards or D0 are missing.
- It checks D0 and its report against the saved fingerprints and stops if they differ.
- It checks the training shards in two steps, on every start and every resume. First, the list of `.parquet` files in the data folder must match the manifest exactly. The training code treats every file except the last as training data, so one stray extra file would silently become training data, and a missing file would silently shorten it. Second, every shard's SHA-256 must match `shards.sha256`, which catches an edited file even if its size did not change. On this node hashing all 100 shards took about 26 seconds from a cold start and about 13 seconds when the files were already cached. If anything differs, the script prints which file and stops before any GPU time is used. `dry-run` does not do these checks.
- The shard check follows symbolic links, as the Python data loader does. (My first version did not, and wrongly reported all 101 shards as missing when the data folder was a symbolic link. A test now covers this.)
- It refuses to reuse a run name that already has results, unless you are resuming a run.
- You cannot override `--run`, `--data-dir`, `--val-data-dir` or `--train-stats-jsonl` from the command line, because the script sets them. This stops two runs from accidentally sharing output or using different data.
- It insists on an explicit `--train-tokens` value, and sets `--eval-tokens=1048576` unless you pass your own.
- The header also describes a short one-step test for the two-GPU node. That test confirms the cluster really reads D0 before the learning-rate sweep starts. **This test has not been run yet.**

### A map of where files go (`STORAGE_PATHS.md`)

New document listing every location: the code and virtual environment in home, the dataset in pool and scratch, D0, checkpoints, logs, and W&B files, plus where SFT, RL and evaluation files go. It says which folders are backed up (home) and which are not (pool, scratch), so final results get copied somewhere safe. It also explains that the paths in it are defaults and patterns, not proof that those files exist.

### Documentation updates

- `PRETRAINING_PROTOCOL.md`: added an explanation of the proposed 1B- and 2B-token "decay branch" checks. These runs are a proposed extra check and are not part of the chosen 3B-token budget. Also added the pool/scratch workflow and changed the example command to use the new launcher. The sections "Batch size" and "Auxiliary loss" are currently empty headings, and "LR Schedule" is one short sentence. Longer drafts of these (the batch-size reasoning and a table of balance-loss values from papers) were written and then removed from the file, so these sections still need their final text.
- `CHANGES_PLAN.md`: rewritten as an ordered to-do list: confirm the settings, prove the new code works on the cluster, run the learning-rate sweep, run the final comparisons, and do the fine-tuning study. The "prepare the data" stage was removed because that work is done. The stage numbers were not renumbered, so they go 1, 2, 4, 5, 6. The two-GPU check that training reads D0 is still open and is listed under "Settle the protocol before spending GPU time" and in the "Still to do" list below.
- `README.md`: rewritten to describe this study instead of the original nanochat "GPT-2 speedrun" project. It now points to the new launcher and the storage map.
- `dev/LEADERBOARD.md`: added notes saying that its commands are historical and are not the instructions for this study.

### Small fixes so the code runs on the cluster

- `nanochat/flash_attention.py`: the code now only tries to load the Flash Attention 3 add-on on GPUs it was built for (compute capability 8.0, 8.6, 8.9 and 9.0). Other GPUs use PyTorch's built-in attention instead. Setting `NANOCHAT_ATTENTION_BACKEND=sdpa` forces the built-in attention on any GPU.
- `nanochat/optim.py`: the optimizer update functions are now only compiled with `torch.compile` when their data is on a GPU. On a CPU they run the same math without compiling. This is what lets the tests run on CPU.
- `pyproject.toml` and `uv.lock`: the `gpu` install option now also requires `setuptools`, as the `cpu` option already did.
- `nanochat/tokenizer.py`: only a comment changed. It no longer points to `tok_train.py`, which was deleted (see below).

### Tests added

- `tests/test_attention_fallback.py`: one test checks that choosing the built-in attention skips loading Flash Attention 3. Another checks that an unsupported GPU (compute capability 10.0) falls back to the built-in attention.
- `tests/test_base_train_smoke.py`: one new end-to-end test trains a tiny model on CPU. Its training folder contains a deliberately broken validation shard, so the run can only succeed if D0 is really used. The test then checks that the D0 path and fingerprint were saved in `config.json` and in the checkpoint. Finally it changes D0 and checks that resuming fails with the "Validation file or SHA-256 differs" error.
- `tests/test_checkpoint_manager.py`: 16 new fast tests for the resume checks. They cover identical shards, a moved folder, a missing shard, an extra shard, a changed size, a different order, a long list of problems, an old checkpoint without a shard list, and the tokenizer rules (same tokenizer, different name, old checkpoint without a name, changed file, missing file, added file, name-only check).
- `tests/test_base_train_smoke.py`: one more end-to-end test. It trains a tiny model, checks that the shard list and tokenizer fingerprints were saved in the checkpoint and in `config.json`, and then tries to resume after: adding a training shard, replacing a shard, removing a shard, changing the tokenizer name in the checkpoint, and changing a tokenizer file fingerprint in the checkpoint. Every one must fail with the right message. (The earlier resume test still passes, so a normal resume gets through the new checks.)
- `tests/test_pretrain_study_launcher.py` (new file, 6 tests, under a second): runs the launcher's `train` mode on tiny fake shards with a fake manifest. It stops before any training would start. It checks that matching data passes, that a shard edited without changing its size is rejected, that a missing shard and an extra shard are rejected, that a data folder that is a symbolic link works, and that `dry-run` skips the check.
- **Full test run** (`python -m pytest tests`, on a CPU-only compute node, about 4 minutes): **227 passed, 18 skipped, 0 failed**. The previous entry reported 200 passed and 18 skipped, so these are the 27 new tests. The 18 skipped tests are the same CUDA-only tests as before; this node has no working GPU, so they still have not been run. The macOS-only memory-limit test that failed before passes on this Linux node.
- I also ran the launcher's data check once against the real 100 shards and the real manifest (using a temporary output folder, so nothing real was written). It passed in about 13 seconds.

### Files removed

These came from the original nanochat project and are not needed for this study, so they were deleted. Anyone who wants them can find them in earlier commits.

- Original launch scripts: `runs/speedrun.sh`, `runs/miniseries.sh`, `runs/scaling_laws.sh` and `runs/runcpu.sh`.
- Chat and inference tools: `scripts/chat_cli.py`, `scripts/chat_rl.py` and `scripts/infer_bench.py`.
- Tokenizer tools: `scripts/tok_train.py` and `scripts/tok_eval.py`. The study uses the existing GPT-2 tokenizer, so nothing here trains a new one. The `--tokenizer nanochat` option still exists but now needs a tokenizer trained elsewhere or from an earlier commit.

### Resumed runs now check the training data and the tokenizer

The D0 check above only protected the validation data. When a run was resumed, nothing confirmed that the **training** data was the same as when the checkpoint was saved. The checkpoint stores the reading position as just "file N, row group M", so if shards had been added, removed or edited in between, the run would have carried on from that position in different data without any error. The tokenizer name saved in the checkpoint was not compared with `--tokenizer` either. This is now fixed in two layers:

- **Inside the training code (`scripts/base_train.py`, `nanochat/checkpoint_manager.py`):**
  - Every checkpoint now saves the list of training shards with their sizes (`train_shards`, in the order the loader reads them). The same list is written to `config.json`.
  - On resume, the current list is compared with the saved one. The run stops with a clear message that names the problem and the files: "missing shards", "extra shards", "shards with a different size", or "same shards, but in a different order". Long lists are shortened to five names.
  - Only names, order and sizes are compared, not the folder path. So moving the same data (for example from pool to scratch) is allowed, but changing the data is not.
  - Every checkpoint now also saves the SHA-256 of each tokenizer file (`tokenizer_identity`). On resume, the tokenizer name must match, and every saved tokenizer file must still exist with the same fingerprint. Extra files added to the tokenizer folder later are allowed, because the GPT-2 cache folder may legitimately gain other tokenizers.
  - Checkpoints made before this change have no saved shard list, so they only produce a warning and continue (the same way old checkpoints without a seed are handled). Old checkpoints without a saved tokenizer fingerprint are checked by name only.
- **Inside the launcher (`runs/pretrain_study.sh train`):** the byte-level check against the manifest described above. The Python check only sees sizes, so it cannot catch a file edited without changing its size. The launcher check can. Resuming through the launcher therefore confirms that the data matches the manifest, and the Python check confirms it matches this particular checkpoint.

The running data fingerprint saved in checkpoints is unchanged. It is still only for comparing runs afterwards (for example, to show that an AdamW run and a Muon run saw the same examples in the same order). It was never meant to detect a changed shard.

One limit remains: if you start a run with the training code directly (not through the launcher), the byte-level hash check does not happen. Only the size comparison on resume does. Use the launcher for real runs.

### Still to do

- Run the one-step, two-GPU check that training reads D0 (described at the top of `runs/pretrain_study.sh`).
- Run the CUDA-only tests and the two-GPU training checks from `CHANGES_PLAN.md`.
- Confirm the settings listed as "Defaults that still need team confirmation" in `PRETRAINING_PROTOCOL.md`.
- Fix the reference to `EXPERIMENT_SPEC.md`, which is not in this checkout.

## GPU test fixes (2026-11-23)

Found by running the full suite and a short CUDA `base_train` on an RTX 5080 (sm_120): 209 passed, 13 skipped.

- **Bug fix:** Flash Attention 3 was loaded from the kernel hub on any CUDA GPU that had a build, including Blackwell (sm_100 B200, sm_120 RTX 50xx), where the first attention call aborts the process ("no kernel image is available for execution on the device"). The data-preparation work above fixed the same bug independently; the rebased code keeps that version (FA3 only on compute capability 8.0, 8.6, 8.9 and 9.0, plus `NANOCHAT_ATTENTION_BACKEND=sdpa`). `test_unsupported_cuda_architecture_uses_sdpa` now covers sm_100, sm_120 and sm_75 and checks that the kernel hub is never queried.
- **Environment:** the `gpu` extra now installs `setuptools`, which torch inductor imports when compiling CPU code (several tests failed without it; the data-preparation branch added the same line).

## Grouped-GEMM MoE dispatch (2026-11-23)

- **Problem:** the per-expert loop gathers tokens with `x[mask]`, whose size depends on the data. Under `torch.compile` this breaks the graph inside the layer loop of `GPT.forward`, so the whole forward ran uncompiled (embedding, lm_head and the fp32 cross-entropy included), and each expert was compiled separately, recompiling for every new token count until the recompile limit. Peak memory doubled (fused cross-entropy lost) and the step slowed down by 1.4× (E=1) to 2.4× (E=8) relative to a dense SwiGLU model with the same active FLOPs.
- **Fix:** `MoEMLP` sorts tokens by expert and runs all experts with one `torch._grouped_mm` per projection on the stacked expert weights, with each expert's segment padded to 16 rows. Shapes are static and nothing syncs with the host, so the model compiles as one graph. Routing, gates, losses, statistics, route replay and capture are unchanged, and so are parameters and checkpoints.
- **Option:** `--moe-dispatch auto|grouped|loop` (`GPTConfig.moe_dispatch`). `auto` picks grouped for bf16 on CUDA and the loop otherwise (CPU tests, fp32). The resolved choice is printed and stored in `config.json` (`moe_dispatch_resolved`).
- **Tests (`tests/test_moe_dispatch.py`):** grouped equals the loop on outputs and all gradients (bitwise on CPU, ≤2e-3 relative on CUDA) for E ∈ {1, 4, 8}, empty experts, unaligned counts, a single token and the bias balancer; zero graph breaks; on CUDA, full-model loss and gradients match, results are deterministic across calls, and a compiled training step is one graph. Mutating the gate or the scatter makes 4–5 tests fail.
- **Benchmark:** `scripts/bench_moe_throughput.py` (spec §8.8) times compiled forward+backward and optimizer steps separately and projects a 262,144-token step. RTX 5080, depth 10, micro-batch 4×2048, time relative to dense:

  | | E=1 | E=4 | E=8 | E=16 |
  |---|---|---|---|---|
  | AdamW, grouped | 1.17× | 1.25× | 1.31× | 1.56× |
  | AdamW, loop | 1.44× | 1.87× | 2.36× | 6.2× (exceeds 16 GB) |
  | Muon, grouped | 1.13× | 1.24× | 1.31× | — (exceeds 16 GB) |
  | Muon, loop | 1.36× | 1.81× | 2.25× | — |

  On the 5080 `torch._grouped_mm` has no native kernel and falls back to one GEMM per expert with a host sync per call, which accounts for the remaining E=1 gap (GPU time equals dense). The B200 numbers need the cluster run.
- **Found while testing:** GPU training is not bitwise reproducible with either dispatch (two identical runs differ after a few steps); the data stream is identical.

## E = 8 sweep and base-model infrastructure (2026-11-24)

Decisions in `PRETRAINING_PROTOCOL.md`: λ = 0.1 for both optimizers (option A), AdamW (0.9, 0.95, 1e-8), clipping 1.0 in every cell, depth 10 and 3B tokens confirmed, E = 8 as the headline cell, LR selection on the held-out validation shard.

- **Validation and D0** (`scripts/base_train.py`, `nanochat/dataloader.py`, `runs/pretrain_study.sh`): validation now reads the validation shard `shard_01822.parquet`, not D0. D0 is sampled from that shard, so validation skips the rows D0 took (`exclude_rows`, matched by D0's `source_shard`/`row_index`); `config.json` records how many. D0 is evaluated alongside via `--heldout-data-dir` / `--heldout-eval-tokens` (logged as `heldout/bpb`, stored in checkpoints, SHA-256 checked on resume) and never used for selection. The launcher passes D0 that way and defaults `--eval-tokens` to 10,485,760.
- **`result.json`** at the end of every run: status, steps and tokens trained, final and minimum validation bpb, final D0 bpb, the evaluation curve, step-0 and final training loss, clipped-step counts and fractions (counted on the GPU, no extra sync), wall time, peak memory and the resolved settings. The evaluation curve and clip counts survive resume.
- **Divergence stop:** a run whose training loss is non-finite, or more than 1 nat above its step-0 loss after warmup, or whose validation bpb is non-finite, stops, writes `result.json` with status `diverged` and exits 0, so a job running several sweep points continues.
- **Sweep plan and jobs** (`nanochat/pretrain_sweep.py`, `scripts/pretrain_sweep.py`): the six E = 8 sweep runs (0.5B tokens, 83-step warmup), LR selection (parabola vertex in log2 LR through the best point and its neighbours; one more point if the best is at an edge; × 0.5635 for 3B), the 3B base-model runs (checkpoints every 1,526 steps) and Slurm job scripts for one B200 per run that skip finished runs and continue past failures.
- **Launcher portability:** the shard-list check no longer uses GNU-only `find -printf`, so the launcher tests also pass on macOS.
- **Tests:** `tests/test_pretrain_sweep.py` (plan, selection, job scripts against a fake launcher, the command line end to end), validation row exclusion in `tests/test_dataloader_data_dir.py`, D0 logging / exclusion / `result.json` / resume check and the divergence stop in `tests/test_base_train_smoke.py`, launcher arguments in `tests/test_pretrain_study_launcher.py`.

## B200 fixes and fine-tuning infrastructure (2026-11-24)

- **Empty-expert gradient on B200** (`nanochat/gpt.py`, commit b7edc71): torch 2.9's native grouped GEMM on sm_100 returns garbage weight gradients for an empty group. Every expert segment now has at least one 16-row block. Full GPU suite on a B200: 267 passed, 13 skipped.
- **Launcher** (commit 3a654e4): torchrun parsed `--run=` as its own `--run-path`; base_train options now follow `--`.
- **Persistence:** every Slurm job written by `nanochat/pretrain_sweep.py` copies small result files (`*.json`, `*.jsonl`, `*.log`, `*.parquet`) from scratch to `$POOL/results/` at the end.
- **Fine-tuning** (`scripts/finetune.py`, `nanochat/finetune_metrics.py`, `nanochat/eval_set.py`, `nanochat/finetune_data.py`, `scripts/make_finetune_data.py`, `scripts/finetune_jobs.py`): spec §2/§6/§7 measurements. One process runs every (LR, seed) cell of a base model, dataset and fine-tuning optimizer, restarting from the base weights with fresh optimizer state; paired data order by seed; per checkpoint on D0 and D1: losses, learning/forgetting, replay terms F_route/F_fixed and the reverse order, per-layer loads, MaxVio, flip rate (raw and chance-normalized), TV, churn, flip causes, expert weight change rho and fine-tuning tokens per expert; per-document loss sums and route tables (uint8) for bootstrapping. Base model: separation S, two-halves reference, router margins. Outputs: config.json, metrics.jsonl/parquet, ckpt_*.npz, result.json. Defaults (spec REC, not yet agreed): codeparrot-clean as the far dataset, 15.7M tokens at 65,536 per step, 3% warmup, 20% decay, weight decay 0, embedding/lm_head LRs 0.1x pretraining, LR grid 1/16..1 x the pretraining LR, 5 seeds, 10 checkpoints. Tested on CPU only (`tests/test_finetune.py`).
- **Report spec:** `docs/report.tex`, the 2026-11-24 draft with the agreed design changes; unagreed implementation defaults are `% NOTE` comments.

## B200 benchmark and E = 8 sweep submission (2026-11-24, night)

- **B200 throughput** (job 30414697, `~/jobs/bench_b200.jsonl` on ORCD, depth 10, grouped dispatch, 0 graph breaks everywhere). ms per 262,144-token step, with time relative to dense in brackets:

  | | E=1 | E=4 | E=8 | E=16 | dense |
  |---|---|---|---|---|---|
  | AdamW, device batch 32 | 404 (1.27×) | 388 (1.21×) | 425 (1.33×) | 410 (1.28×) | 320 |
  | AdamW, device batch 64 | 385 (1.19×) | 374 (1.15×) | 386 (1.19×) | 403 (1.24×) | 325 |
  | Muon, device batch 32 | 376 (1.32×) | 405 (1.43×) | 385 (1.36×) | 438 (1.54×) | 284 |
  | Muon, device batch 64 | 366 (1.25×) | 411 (1.41×) | 375 (1.28×) | 430 (1.47×) | 292 |

  Peak reserved memory ≤ 44 GB at 32 and ≤ 65 GB at 64. The overhead relative to dense stays at 1.2–1.5×, more than the ~1.08× expected from the RTX 5080 profile; single measurements, so differences of a few percent (e.g. E = 4 vs E = 8) are within noise.
- **Device batch stays 32** for the main runs (protocol entry of the same date): 64 would be 9% (AdamW) / 3% (Muon) faster, but the balance loss is computed per micro-batch, so it changes the balancer objective relative to the sweep. The handoff's "numerically equivalent" was wrong for MoE.
- **E = 8 sweep resubmitted** with the launcher fix: jobs 30416147 (AdamW) and 30416148 (Muon).
- **Bad node node5800-c1:** job 30416147 landed there and every run stopped with "Stage the dataset": that node mounts `/orcd/scratch/orcd/014` but not `hgo/` inside it (checked with `srun -w node5800-c1`); node5700-c1 and node5701-c1 see it. Job scripts now carry `#SBATCH --exclude=node5800-c1` (`SlurmSettings.exclude`, `--exclude` on `scripts.pretrain_sweep jobs` and `scripts.finetune_jobs`; `''` for none) and stop at once, naming the node, when the scratch directory is not visible. Muon job 30416148 was cancelled before it started.
- **W&B offline by default:** the next attempt (job 30416809, node5700-c1) stopped at `wandb.init` ("api_key not configured (no-tty)"); ORCD has no W&B login. The launcher now exports `WANDB_MODE=offline` unless the caller sets it (files under `$WANDB_DIR` on scratch, syncable later); the metrics JSONL remains the record. Muon job 30416810 was cancelled before it started.
- **W&B online with the cluster key:** the W&B API key is now in `~/.netrc` (machine api.wandb.ai, mode 600) on ORCD and locally, and compute nodes reach api.wandb.ai. The launcher defaults to `WANDB_MODE=online` when `WANDB_API_KEY` is set or `~/.netrc` (or `$NETRC`) has an api.wandb.ai entry; without a key it stays offline. The first run of each sweep job (`e8-sweep-adamw-lr0.001-s42`, `e8-sweep-muon-lr0.002-s42`) started before this and logs offline under `$SCRATCH/wandb/`; sync with `wandb sync` if wanted.
- **Sweep running** (jobs 30417229 AdamW on node5501-c1, 30417230 Muon on node5700-c1): step-0 validation bpb 3.338, D0 bpb 3.327; ~415 ms/step AdamW, ~400 ms/step Muon (~13 min per run); `config.json` shows the validation shard `shard_01822.parquet` with 1,881 D0 documents excluded.
- **E = 8 sweep, first grid finished** (jobs 30417229/30417230, 47/44 min, all six runs completed, none diverged, 2–3% of steps clipped). Final validation bpb at 0.5B tokens: AdamW 1e-3 **1.0197**, 2e-3 1.0294, 4e-3 1.0579; Muon 2e-3 **1.0034**, 4e-3 1.0176, 8e-3 1.0396 (D0 bpb ~0.015 lower throughout, same order). Both optima sit at the low edge, so `select` asks for ×½. Run in one go: ×½ and ×¼ for both (AdamW 5e-4, 2.5e-4; Muon 1e-3, 5e-4; jobs 30421535/30421537). The ×¼ point enters the parabola only if ×½ is best, in which case the protocol would ask for it next anyway, so the selection is unchanged and a round trip is saved.

## E = 8 LR selection and base-model submission (2026-11-25)

- **Extension results** (jobs 30421535/30421537): AdamW 5e-4 1.0432, 2.5e-4 1.0797; Muon 1e-3 1.0060, 5e-4 1.0278. The ×½ points lost, so the original low-edge points are the optima and both curves are convex over 4 octaves.
- **Selection** (`select --extra-lr adamw=0.0005 adamw=0.00025 muon=0.001 muon=0.0005`, `~/jobs/lr_selection.json`): parabola vertex in log2 LR through the best point and its neighbours. AdamW 1.155e-3 at 0.5B → **6.511e-4** at 3B; Muon 1.575e-3 at 0.5B → **8.874e-4** at 3B. Muon's optimum is ~1.4× AdamW's (Muon's curve is flat between 1e-3 and 2e-3: 1.0060 vs 1.0034).
- **Base models submitted** (E = 8, 3B tokens, device batch 32): seed 42 AdamW 30425713, Muon 30425714; seed 43 30425715/30425716; seed 44 30425717/30425720 (the 2-GPU limit runs two at a time).
- **Fine-tuning data on the login node failed:** both `make_finetune_data` processes stalled for ~50 min after downloading (a shard written, then no progress, processes in uninterruptible I/O, even `import huggingface_hub` from the venv took > 60 s); everything was fast again once they were killed, consistent with the login node's per-user memory limit. Rerun as a CPU Slurm job (`~/jobs/make-finetune-data.sbatch`, `mit_normal`, 64 GB, job 30425733), reusing the raw downloads.
- **Hugging Face token** installed at `~/.cache/huggingface/token` (mode 600) locally and on ORCD; it authenticates and can read the gated `bigcode/starcoderdata` (terms accepted). Our loader (`nanochat/finetune_data.py`) downloads without auth, so StarCoderData would need a loader change; the far-dataset choice (codeparrot-clean vs StarCoderData) is still open.
- **Fine-tuning data prepared** (job 30425733, `mit_normal`; 38 s and 16 s; peak RSS 6.6 GB each, so the two login-node processes together exceeded the per-user limit). WikiText-103: train 29,444 articles (518M characters), held-out D1 = official validation, 60 articles (1.1M characters); detokenized text reads cleanly ("Little Rock's", "U.S."). codeparrot-clean: train 2 files, 98,534 files of code (1.0B characters); D1 = codeparrot-clean-valid, 61,373 files (596M characters). Note: WikiText's D1 has only 60 documents, which limits a document-level bootstrap on it.
- **Seed-42 base models running** (node5600-c1, node5701-c1): ~400 ms/step, ETA ~75 min; seeds 43/44 queued (QOSMaxCpuPerUserLimit).
- **Transfer check at E = 8** (decision in the protocol): seeds 43/44 held (`scontrol hold`, jobs 30425715–30425720); 3B runs at ×0.5 and ×2 the transferred LR, seed 42, final checkpoint only: AdamW 3.256e-4 (30427007), 1.302e-3 (30427014); Muon 4.437e-4 (30427015), 1.775e-3 (30427016). New: `RunSpec` stage `xfer`, `transfer_check_runs`, `check_transfer` (vertex, offset in octaves, implied exponent), `jobs --stage transfer` and `transfer-check` in `scripts/pretrain_sweep.py`, with tests.
- **Seed-42 base models finished** (1 h 26 min AdamW, 1 h 24 min Muon; 0% of post-warmup steps clipped). Final validation bpb: AdamW **0.9180**, Muon **0.9015** (D0: 0.9063, 0.8902). Eight checkpoints each (every 1,526 steps plus the final one), 37 GB / 28 GB on scratch; results copied to pool.
- **Second bad node, node5702-c1:** transfer-check job 30427014 landed there and stopped after 1 s with the new "Scratch directory ... is not visible" message. Added to `SlurmSettings.exclude` (now `node5800-c1,node5702-c1`) and to the queued and held jobs (`scontrol update ExcNodeList=`); AdamW ×2 resubmitted.
- **Fine-tuning smoke on a B200** (job 30445993, one cell: base `e8-main-adamw-s42`, WikiText-103, AdamW 1.628e-4, seed 1): 240 steps, 104 s for the cell, 2 min 20 s for the job, peak RSS 16 GB; base D0 loss 3.1245, D1 3.5073; final learning 0.204, forgetting 0.119, F_route ~0.001; all outputs written (config, metrics.jsonl/parquet, ten ckpt_*.npz, result.json, 19 MB). The first attempt (job 30434333) stopped at once: WikiText's D1 file has only 236,411 tokens, fewer than the default `--eval-tokens` 1,048,576, so the smoke ran with `--eval-tokens 235520` (115 rows). The real WikiText cells need a decision on D1 (see open questions). Output deleted afterwards.
- **Transfer check, first round** (`transfer-check`, `~/jobs/transfer_check.json`), final validation bpb at 3B tokens, seed 42:

  | | ×0.5 | ×1 (base model) | ×2 |
  |---|---|---|---|
  | AdamW (6.511e-4) | 0.9280 | 0.9180 | **0.9130** |
  | Muon (8.874e-4) | 0.9043 | **0.9015** | 0.9050 |

  Muon: vertex 8.54e-4, −0.06 octave from the transferred LR, implied exponent −0.34 (assumed −0.32); the transfer holds. AdamW: ×2 (1.302e-3, above the 0.5B optimum 1.155e-3) is best, so the 3B optimum is at or beyond it, more than 1 octave from the transferred LR, and the AdamW base model is ≥ 0.005 bpb off its optimum (the seed-42 AdamW–Muon gap is 0.0165). New `--extra-factor` (`jobs --stage transfer` and `transfer-check`) extends the check past an edge; submitted AdamW ×4 (2.604e-3, job 30446667) and ×8 (5.209e-3, job 30446668). Seeds 43/44 stay held.
- **Transfer check, AdamW extended** (jobs 30446667/30446668): ×4 (2.604e-3) 0.9178, ×8 (5.209e-3) 0.9345. AdamW at 3B over the five points: 0.9280, 0.9180, **0.9130**, 0.9178, 0.9345; vertex **1.311e-3**, +1.01 octaves from the transferred 6.511e-4, implied exponent +0.07 (assumed −0.32): AdamW's 3B optimum is slightly above its 0.5B optimum (1.155e-3). Muon unchanged (−0.06 octave).
- **AdamW base models rerun at 1.311e-3** (rule in the protocol: offset > 0.25 octave). `transfer-check` now also writes `lr_selection_3b.json` (`selection_after_transfer`: the transferred LR, or the vertex beyond 0.25 octave). The superseded seed-42 AdamW base model (6.511e-4, final val 0.9180) was moved, on scratch and in the pool (checkpoints, results, logs), to `e8-xfer-adamw-lr0.000651-s42`, where `transfer-check` now looks for the ×1 point first; its eight checkpoints are kept. New jobs from `jobs --stage main --selection ~/jobs/lr_selection_3b.json --seeds 42 43 44` (`~/jobs/main-v2/`): AdamW s42/s43/s44 30452701–30452703; the held AdamW s43/s44 (30425715/30425717, at the old LR) were cancelled; Muon s43/s44 (30425716/30425720, LR unchanged, scripts identical to the new ones apart from the exclude list, which was updated in place) released with Nice=100 so AdamW s42 runs first.
- **AdamW base models at 1.311e-3, seeds 42 and 43 finished** (jobs 30452701/30452702, 1 h 27 min each, 0% of post-warmup steps clipped, eight checkpoints each): final validation bpb **0.9126** and **0.9127** (D0 0.9010, 0.9008). The transfer-check run at 1.302e-3 gave 0.9130, so the seed-to-seed spread looks like ~0.0005 bpb. Seed-42 gap to Muon (0.9015): 0.011 bpb, against 0.0165 with the transferred AdamW LR. AdamW s44 and Muon s43/s44 are queued (Priority). Scratch at 214 GB.
- **AdamW s44 and Muon s43 finished** (jobs 30452703/30425716, node5600-c1/node5601-c1, 1 h 25 min / 1 h 23 min, 0% clipped): AdamW s44 **0.9171** (D0 0.9055), Muon s43 **0.9010** (D0 0.8896). AdamW s44 trails s42/s43 by ~0.004 bpb from step 1,000 to the end (evaluation history), a steady offset rather than a late instability, so AdamW's seed spread is ~0.004 bpb, not the ~0.0005 suggested by s42/s43 alone. Per-seed Muon lead so far: 0.011 (s42), 0.012 (s43). Muon s44 running (job 30425720, step ~9,700 of 11,445 at 10:18).
- **Config check across the six base models** (`config.json`, all flattened keys): within each optimizer the runs differ only in seed, run name, host, job id, timestamps and git commit (Muon s42 at 87b45c6, the rest at cfc69da; the diff between them touches only the sweep tooling, tests and docs). Optimizer groups are identical apart from the matrix/router LR of the optimizer in use.
- **LR choice on held-out D0 instead of validation** (D0 never selects anything; this only checks that the choice does not depend on the eval set): the parabola vertices agree to ≤ 0.015 octave in all four comparisons (0.5B sweep AdamW 1.155e-3 vs 1.163e-3, Muon 1.575e-3 vs 1.574e-3; 3B transfer check AdamW 1.311e-3 vs 1.320e-3, Muon 8.54e-4 vs 8.63e-4). D0 bpb is lower by a nearly constant 0.014 (0.5B) / 0.012 (3B) at every LR.
- **All six E = 8 base models done.** Muon s44 (job 30425720, 1 h 23 min, 0% clipped): **0.9005** (D0 0.8887). Final validation bpb, seeds 42/43/44: AdamW (1.311e-3) 0.9126 / 0.9127 / 0.9171, mean 0.9141, sd 0.0026; Muon (8.874e-4) 0.9015 / 0.9010 / 0.9005, mean 0.9010, sd 0.0005. Per-seed Muon lead 0.011 / 0.012 / 0.017, mean 0.013. Eight checkpoints each; results in the pool; scratch at 306 GB.
- **Scratch opened to all cluster users (2026-11-25, at the user's request):** `chmod o+rx /orcd/scratch/orcd/014/hgo` (was `drwx------`; `public/` is its only entry and everything below was already world-readable, umask 0002). Before opening, every file except weights/parquet/npz was scanned for the W&B and HF tokens: none found. Pool (`/orcd/pool/006/hgo/nanochat-optimizer-mismatch`) and `~/jobs` were already readable by path. Note: the pool copy of `base_checkpoints` is 12 GB because the `meta_*.json` files are 0.4–0.8 GB each; worth checking what fills them.
- **Far fine-tuning dataset: StarCoderData (2026-11-25, user decision)**, replacing codeparrot-clean (`nanochat/finetune_data.py`, `scripts/make_finetune_data.py`). `prepare_starcoderdata` reads one language directory of the gated `bigcode/starcoderdata` (default `python`, 59 files of ~0.4 GB): training = the first `--starcoder-train-files` files (default 1); held-out D1 = `--starcoder-val-docs` (default 20,000) documents sampled with a fixed seed from the language's last file, which training never reads. StarCoderData has no validation split; the sample is shuffled because `build_eval_set` scores D1 from the start of the file and the source files are not in random order. The token comes from `$HF_TOKEN` or `~/.cache/huggingface/token` and is sent as an unredirected header, so the redirect to the storage CDN does not carry it. The dataset name in fine-tuning jobs becomes `starcoderdata`. Open: Python only vs a multi-language mix (the report text says 86 languages). Local `tests/test_base_train_smoke.py` fails 6 tests before and after this change (`ModuleNotFoundError: setuptools` in the local venv); unrelated.
- **Fine-tuning protocol decisions (2026-11-25, user):** LR chosen per cell by lowest final D1 loss (mean over seeds; the matched-learning frontier is a robustness check only); log-spaced checkpoints; the fine-tuning length ablation runs first as a pilot. Recorded in PRETRAINING_PROTOCOL.md ("Fine-tuning: LR selection, checkpoints and length pilot") and the report's LR sentence. StarCoderData Python split measured: first file 218,079 documents, 1.04B characters, ~490M GPT-2 tokens (0.466 tokens per character on 4,380 sampled documents); whole split 59 files, 23.2 GB, ~28B tokens (scaled by file size).
- **`scripts/finetune.py`: log-spaced checkpoints and decay branches.** `--checkpoint-spacing log` (default; `linear` with `--n-checkpoints` keeps the old spacing): 2, 4, 8, ... below the end of the constant phase, that end, mid-decay, last step. `--branch-tokens L1 L2 ...` runs further lengths as decay branches of one trunk (the longest length): at each shorter length's branch point the model state, optimizer state, expert counts and data fingerprint are copied, the branch's decay is run on the batches the trunk would see (a replay buffer hands them back to the trunk), then the trunk is restored. Warmup is fixed in steps from `--train-tokens`, so a branch equals a separate run of its length; checkpoints before a branch point are measured once and shared (rows rewritten per branch, `.npz` hard-linked). Outputs per length in `<cell>-T<steps>/`; rows gain `ft_steps`. `scripts/finetune_jobs.py` gains `--branch-tokens`, `--out-root` and `--job-prefix`. Tests: `test_log_spaced_checkpoints`, `test_decay_branches_equal_separate_runs` (a 4-step branch and the 8-step main length match separate runs in data fingerprint, curves and expert counts), and the job pass-through.
- **StarCoderData built** (job 30493369 on `mit_data_transfer`, 33 s, 5.6 GB peak; the same job sat for hours in `mit_normal`'s queue and was cancelled as 30490178): train 218,079 documents (1.04B characters) from `python/train-00000-of-00059.parquet`; D1 20,000 documents (91.8M characters) sampled from `python/train-00058-of-00059.parquet`. Manifest copied to `results/e8/starcoderdata_manifest.json`.
- **Length pilot submitted** (hgo account, 2026-11-25 13:48 EST): jobs 30493469–30493472 (`/home/hgo/jobs/ft-pilot/`), seed-42 base models × fine-tuning optimizer, StarCoderData, 5 LRs × seeds 1–3, lengths 60/240/960 steps as decay branches; outputs `$SCRATCH/finetune_pilot/`. Pending at handoff.
- **Handoff to Nazar's agents** (2026-11-25): HANDOFF.md rewritten with the current state; LR selection files (`lr_selection.json`, `transfer_check.json`, `lr_selection_3b.json`) copied from `/home/hgo/jobs/` to `results/e8/` so other accounts can pass them to `finetune_jobs --selection`.
- **WikiText D1 enlarged (2026-11-25, user decision):** D1 = official validation (60 articles) + test (62) + training articles sampled with seed 0 and removed from training (`assemble_heldout`, `--wikitext-d1-tokens`, default 1.1M GPT-2 tokens incl. one BOS per article), shuffled with seed 1. Rebuilt (job 30495806, `mit_data_transfer`, 43 s): D1 268 articles, 1,100,545 tokens, 5.1M characters; training 29,298 articles (146 moved), 515M characters. Checked on the login node: `build_eval_set` at the default 1,048,576 tokens gives 512 rows, 1,048,317 scored tokens, 260 articles. Before this, D1 was the validation split alone (60 articles, 0.24M tokens), too small for the default evaluation. `finetune_data/` made world-writable (`chmod -R o+rwX`) at the user's request; pretraining data left read-only.
- **Pilot split between accounts (2026-11-25 14:15 EST, user):** hgo's queued matched-pair jobs 30493471 (AdamW→AdamW) and 30493472 (Muon→Muon) cancelled; Nazar runs those two. hgo's mismatched pairs 30493469/30493470 keep running (started 13:49/13:51). Branch code verified on the B200: all finished trunks wrote 60/240/960-step results with 8/10/12 checkpoints; ~4.8 min per trunk, ~75 min per job. Fine-tuning job scripts now `export PYTHONUNBUFFERED=1` (the running jobs' Slurm logs were empty because stdout was block-buffered).
- **D0 loss gap explained (2026-11-25; `dev/d0_eval_gap.py`, job 30498480 on an L40S in `mit_preemptable`; results in `results/e8/d0_eval_gap/`).** The pretraining held-out evaluation (best-fit packer) and the fine-tuning evaluation (`nanochat/eval_set.py`, contiguous packing in file order) score different tokens with different context. Reproduced exactly: best-fit gives D0 bpb 0.9010 / 0.8903 / 0.9064 (AdamW s42 / Muon s42 / old AdamW 6.51e-4), matching pretraining; the contiguous set gives 3.176 / 3.165 / 3.195 nats/token (the smoke's 3.1245 is the old AdamW on the first 115 rows: 3.1245 here too). Gap for AdamW s42: 3.176 − 2.932 = 0.244 nats. Cause: in the contiguous set 49% of scored tokens (515,625 of 1,047,645) belong to a document that began in an earlier row, so their earlier context is cut off; they average 3.377 nats vs 2.982 for tokens whose document starts in the same row; the first 16 positions of a row average 8.0 nats, positions 16–127 4.0. On the 426,985 (document, position) pairs both evaluations score, the context-cut pairs cost +0.450 nats (3.343 vs 2.892) and the intact pairs only +0.016 (2.951 vs 2.935); cut tokens are 49% of the set, so the context cut accounts for roughly 0.2 of the 0.24 nats, and the choice of tokens (the contiguous set scores the first 932 documents whole, incl. 297K tokens at document positions ≥ 2048; best-fit favours documents that fit a row and crops the rest) for the remainder. Same pattern for Muon (gap 0.268) and the old AdamW (0.246). Neither number is wrong; the fine-tuning D0 and D1 losses are measured on partly context-starved tokens. Forgetting (a difference on identical tokens) is still consistent within the study; a fix is proposed, not applied (it would change the pilot's measurements).
- **Fine-tuning evaluation switched to best-fit packing (2026-11-25, user decision: "fix it now and rerun the pilot").** `nanochat/eval_set.py`: `build_eval_set(..., packing="bestfit")` (default) builds the pretraining loader's rows (`bestfit_rows`: same 128-document read chunks, 1,000-document buffer, largest-fit / crop-shortest) while keeping each token's document (`doc_rows` = file row per compact document ID); documents are read once instead of wrapping. `--eval-packing` in `scripts/finetune.py` (recorded in `config.json`); `contiguous` keeps the old packing. Test `test_bestfit_eval_set_reproduces_the_pretraining_loader_rows` (rows identical to the loader's; every scored target is the right token of its document; `bestfit_capacity` exact). On the real D0: rows 0–349 identical to the pretraining held-out evaluation; from row 350 the pretraining loader had wrapped to the start of D0 (1,881 documents) and scored documents a second time, which the new set does not: 1,047,614 scored tokens from 1,474 documents. StarCoderData D1: 1,047,642 tokens, 1,446 documents.
- **WikiText D1 resized for best-fit** (job 30499948, `mit_data_transfer`): with best-fit each row holds about one article's beginning, so the 268-article D1 filled only 220 rows. `prepare_wikitext103(d1_rows=512)` now adds seeded training articles (10 at a time) until `bestfit_capacity` reaches 512 rows: 632 articles (60 validation + 62 test + 510 training), 2.50M tokens; the evaluation scores 1,048,461 tokens from 627 articles. Training 28,934 articles, 110.6M tokens. Manifest in `results/e8/wikitext103_manifest.json`.
- **Best-fit throughput of the fine-tuning training sets** (lengths simulated with `bestfit_capacity`, file order): WikiText one pass = 23,924 rows = 49.0M training tokens (55% of its tokens are cropped away; articles average ~3,800 tokens), so the 960-step (62.9M-token) length needs 1.28 passes; StarCoderData one pass = 105,372 rows = 215.8M tokens (0.29 passes). Open: how to handle WikiText at 960 steps.
- **Pilot rerun with the new evaluation:** the old pilot jobs 30493469/30493470 cancelled at 14:36 (5 of 15 trunks done each); their outputs moved to `$SCRATCH/finetune_pilot_v0_contiguous_eval/` (deletable). Resubmitted the mismatched pairs as 30500290 (AdamW s42 → Muon) and 30500292 (Muon s42 → AdamW), scripts in `/home/hgo/jobs/ft-pilot-v1/`, outputs `$SCRATCH/finetune_pilot/`. Nazar runs the matched pairs from commit 0c86b24 or later.

- **Seed-42 fine-tuning checkpoint pin (2026-11-25):** `scripts.finetune` defaults to the shared HGO base checkpoint directory and step 11,445, accepts only the AdamW/Muon seed-42 run names from that directory, checks metadata and SHA-256 of `model_011445.pt` before loading, and records the model path/hash in each fine-tuning `config.json`. Generated Slurm jobs pass the same directory and step explicitly. Explicit custom checkpoint directories remain available for tests or future studies.

- **Fine-tuning analysis script (2026-11-25):** `scripts/analyze_finetune.py` validates completed seed-42 E=8 grids and paired data identity, selects each arm's LR by mean final D1 loss across seeds, flags grid-edge winners, finds the minimum interpolated forgetting at a predeclared common learning level, calculates both optimizer-mismatch contrasts, reads per-layer routing diagnostics from JSONL, and saves CSV/JSON tables plus plots. Its paired seed/document bootstrap holds selected LRs fixed and checks per-document arrays against result curves. Four targeted tests cover threshold geometry, complete LR grids, paired resampling, and end-to-end output. The HGO pilot is still incomplete; no scientific result has been reported from it.

- **Analysis across the split pilot:** `scripts/analyze_finetune.py` accepts repeated `--root` arguments, combines hgo's mismatched-pair outputs with Nazar's matched-pair outputs, and checks common evaluation data, training data, and paired data fingerprints. A synthetic end-to-end test splits the two base models across separate output roots.

- **Analysis script checks the evaluation packing (2026-11-25):** `scripts/analyze_finetune.py` reads the `packing` field (`bestfit` or `contiguous`) from each run's evaluation identity and requires every combined run, across repeated `--root` arguments, to share one packing and the same D0 and D1 identity (file hash, rows, sequence length, documents, scored tokens). A run without the field is treated as the original `contiguous` packing and is refused in a mix with `bestfit` runs; mixed packings or an unknown value stop the analysis with a plain message. The per-document arrays are checked against the config (document count, scored tokens) and, when `base/eval_set_D0.pt` and `eval_set_D1.pt` are present, against the saved sets (compact document IDs, matching per-document counts, one increasing file row per document, and no best-fit document split across rows). `analysis.json` and the printed summary now state the packing and how many runs lacked the field. Tests: synthetic grids for both packings, legacy and mixed cases, corrupted saved sets, and real sets built by `build_eval_set`.
- **Restarted pilot sanity check passed:** AdamW s42 base D0 loss under the new evaluation 2.9386 nats/token (pretraining 2.932; the 0.007 difference is the pretraining evaluation scoring some D0 documents twice), StarCoderData D1 2.8495; `config.json` records `packing: bestfit` for D0 and D1, 1,474 D0 documents.
- **StarCoderData D1 composition (2026-11-25, user: option 1):** keep best-fit; D1 = 1,446 whole Python files of ≤ 2,048 tokens (median 663; 26% of D1's files are longer than a row and never scored; 301 short files are cropped only to fill row ends). WikiText D1 by contrast scores 627 of 632 articles, 509 of them by their first 2,048 tokens (81% of scored tokens). Recorded in the protocol and as a `% NOTE` in the report.
- **Report prose:** reverted my added clause in the report's fine-tuning LR item to the authors' original text and moved the content into a `% NOTE` comment (the report states the authors did not use AI to draft it).
- **WikiText pilot length (2026-11-25, user):** 60 / 240 / 720 steps (`--branch-tokens 3932160 47185920`) instead of 960, so the longest run stays within one best-fit pass of WikiText's training split (23,040 of 23,924 rows); 960 steps would have drawn its last 6,796 rows (22%, from about step 748, i.e. most of the decay) from a second pass. The 60- and 240-step runs equal the StarCoderData pilot's. Not yet assigned or submitted.
- **StarCoderData pilot, mismatched pairs done (best-fit evaluation):** 30500290 (AdamW s42 → Muon, 1 h 17 min) and 30500292 (Muon s42 → AdamW, 1 h 09 min), all 90 runs completed (15 trunks × 3 lengths each). Mean over seeds 1–3, learning / forgetting (nats/token) at 60 / 240 / 960 steps:
  AdamW s42 → Muon: 5.55e-5 0.767/0.062, 1.142/0.205, 1.455/0.521; 1.11e-4 0.839/0.072, 1.247/0.220, 1.541/0.509; 2.22e-4 0.943/0.091, 1.362/0.249, 1.617/0.507; 4.44e-4 1.076/0.129, 1.458/0.305, 1.678/0.563; **8.87e-4** 1.194/0.216, 1.516/0.460, 1.710/0.802 (lowest D1 loss at every length = top of the grid → edge).
  Muon s42 → AdamW: 8.19e-5 1.043/0.150, 1.331/0.299, 1.534/0.541; 1.64e-4 1.111/0.205, 1.387/0.368, 1.584/0.601; 3.28e-4 **1.150**/0.319, 1.425/0.520, 1.620/0.787; 6.55e-4 1.123/0.635, **1.436**/0.860, **1.631**/1.206; 1.31e-3 0.792/1.757, 1.387/1.620, 1.606/1.897 (selected 3.28e-4 at 60 steps, 6.55e-4 at 240 and 960; interior).
  Seeds agree to ≤ 0.005 in learning and mostly ≤ 0.03 in forgetting (AdamW 1.31e-3 at 60 steps is unstable: learning 0.65–0.88). Learning still rises 0.2–0.3 nats from 240 to 960 steps while forgetting roughly doubles. For AdamW fine-tuning the D1-selected LR buys little learning for much forgetting (240 steps: 6.55e-4 vs 3.28e-4, +0.011 learning, +0.34 forgetting). No mismatch comparison yet (needs Nazar's matched pairs).
- **Edge extension submitted** (protocol edge rule): job 30512566, AdamW s42 → Muon at ×2 and ×4 the Muon pretraining LR (1.775e-3, 3.550e-3), seeds 1–3, same branches and output root; scripts in `/home/hgo/jobs/ft-pilot-ext/` (commit 65155fa; numerically the same fine-tuning code as 0c86b24 plus Nazar's checkpoint pin).
- **Main-grid decisions (2026-11-25, user):** 3 fine-tuning seeds; fine-tune all three base-model seeds (42, 43, 44); seeds 43 and 44 reuse the LRs selected on seed 42 (no grid); ℓ0 chosen after seeing the curves (protocol adds a safeguard: pick it from the learning curves before computing the forgetting contrast, and also report the contrast across the whole common learning range). Main fine-tuning length still open. Note: `FINETUNE_BASE_CHECKPOINTS` (Nazar's pin) admits only the seed-42 bases; seeds 43/44 need adding (with their SHA-256) before the main grid.
- **Seed-42 StarCoderData learning-rate selection final (2026-11-25):** extensions 30512566 (hgo, AdamW → Muon), 30515353 (Nazar, Muon → Muon) and 30521188 (hgo, AdamW → AdamW) all at 2× and 4×, 29–30 min each. All 78 cells have 3 completed seeds (`results/e8/finetune_pilot_starcoderdata_summary.json`: mean learning, forgetting, D1 loss per pair, length, LR). Selected (lowest mean final D1 loss), 60 / 240 / 960 steps: AdamW → AdamW 1.31e-3 / 1.31e-3 / 6.55e-4; AdamW → Muon 1.77e-3 / 1.77e-3 / 8.87e-4; Muon → AdamW 3.28e-4 / 6.55e-4 / 6.55e-4; Muon → Muon 1.77e-3 / 8.87e-4 / 8.87e-4; all inside their grids. Close calls: AdamW → Muon at 60 steps (1.77e-3 vs 3.55e-3, 0.0008 nats of D1 loss) and AdamW → AdamW at 960 (6.55e-4 vs 1.31e-3, 0.002). AdamW → AdamW at 5.24e-3 diverged at 60 and 240 steps (learning −1.9 and −0.2, forgetting 6.5 and 5.0). These are the rates the seed-43/44 main grid uses. Pilot report: https://claude.ai/artifact/2uN17JfULvGvtcTFzYUgKx (private to the user until shared).
- **WikiText pilot assigned to Nazar (2026-11-25, user):** HANDOFF.md §5 now gives the full procedure on Nazar's account, following the StarCoderData pilot's conventions: commit ed76421 or later; shared WikiText data (no rebuild); `finetune_jobs` with `--branch-tokens 3932160 47185920` (60 / 240 / 720 steps), seeds 1–3, 5-point grid, output root `/orcd/scratch/orcd/010/ndrugov/finetune_pilot`; early checks (best-fit packing, branch lengths, 8 warmup steps, base D0 ≈ 2.94 / 2.90, D1 1,048,461 tokens from 627 articles); edge extensions until interior; `analyze_finetune` per length; summary to `results/e8/finetune_pilot_wikitext103_summary.json`. §6 next steps renumbered (pin seeds 43/44, main grid, analysis).
- **Seeds 43/44 pinned; per-pair LRs in the job generator (2026-11-25):** `FINETUNE_BASE_CHECKPOINTS` now holds all six main base runs (AdamW/Muon × seeds 42, 43, 44; SHA-256 of `model_011445.pt`, the final step of every main run). `base_run_seed()` reads the seed from the run name, and `scripts/finetune.py` and `scripts/analyze_finetune.py` check the checkpoint's recorded seed against it instead of 42 (`analyze_finetune.BASES` still lists only the seed-42 bases; the main-grid analysis will extend it). `scripts/finetune_jobs.py --pair-lr-fractions PRE:FT=F1,F2` gives one (pretraining, fine-tuning) optimizer pair its own LR fractions. Test `test_main_grid_jobs_use_each_pairs_lrs_on_every_pinned_base_seed`.
- **StarCoderData main grid (seeds 43/44) and long length pilot (seed 42) submitted (2026-11-25, user: "do 1 and 2 together"):** see the protocol's "Fine-tuning main grid". The long pilot runs to 3,200 steps, not the 3,840 first suggested: one best-fit pass of the training file is 3,293 steps (the ~490M-token figure is before best-fit cropping).
- **Decay-branch replay bug fixed (2026-11-25).** Found while checking that branches share their seed's data order (they do: every completed pilot run with the same dataset, seed and length has the same data fingerprint across LRs, pairs and both accounts). But the WikiText pilot's 720-step trunks and Nazar's separate 720-step seed-43/44 runs, same seed and settings, had different fingerprints. Cause: the best-fit loader yields views of one persistent buffer that it overwrites on every call, and `ReplayLoader.record()` stored those views, so on `rewind()` the trunk replayed the branch's last batch once per recorded step. With one batch per step (65,536 tokens = 32 × 2,048), every pilot run longer than the shortest branch trained steps 49–60 on step 60's batch (batches 49–59 never seen), and the trunk (960 StarCoderData, 720 WikiText) also steps 193–240 on step 240's batch: 12 of 240 and 60 of 960/720 steps. 60-step runs and runs without branches are unaffected. Fix: record clones. `test_decay_branches_equal_separate_runs` only compared the branches, whose own steps are correct, and missed it; it now also compares the trunk with a separate run (fails on the old code: fingerprint 797012921 vs 1857547556), plus `test_replay_loader_replays_the_branch_batches_from_a_buffer_reusing_loader`. Held hgo jobs 30554387–30554401 (long pilot and seed-43/44 main grid; all branched); cancelled 30554386 after 3 min. Reruns of the affected pilot lengths: pending user decision.
- **Impact of the replay bug, measured (2026-11-25).** (1) Clean reference: Nazar's WikiText seed-43/44 runs are unbranched 720-step runs at the seed-42 pilot's 720-step LRs, with the same data order and checkpoint steps. Seed 42 minus mean(43, 44), fine-tuning seeds 1–3: before the bad windows (steps 16, 32) the gap is base-seed noise (learning ≤ 0.005, forgetting ≤ 0.007); at step 64, just after steps 49–60, learning drops by 0.16–0.28 nats (it goes negative for three pairs) and forgetting rises by 0.10–0.22; at step 256, after 193–240, learning drops by 0.22–1.07 and forgetting rises by 0.18–0.93; most of it recovers, but at 720 steps learning is still lower by 0.019–0.029 (6–8% of the ~0.39 learned; s43 vs s44 agree to 0.003) and forgetting higher by 0.004–0.022 (s43 vs s44 differ by up to 0.025 there, so forgetting is the noisier estimate). (2) The damage depends on LR and optimizer (dips in the contaminated trunks relative to the neighbouring checkpoints): larger at higher LR, and after the 48-step window larger for Muon fine-tuning (StarCoderData at step 256: Muon → Muon −0.09 at 5.55e-5 to −0.54 at 3.55e-3; AdamW → AdamW −0.07 to −0.13 across its grid). So the 240- and 960/720-step selections were biased toward lower LRs (the drop in selected LR from 240 to 960 steps may be partly this artifact), and Muon fine-tuning was penalised more than AdamW, which biases the mismatch contrasts. Unaffected: all 60-step results (incl. the AdamW → AdamW 5.24e-3 divergence), base evaluations, eval sets, and Nazar's unbranched WikiText seed-43/44 runs (their LRs came from the contaminated selection). Conclusion: the 240/720/960-step pilot results, the selected LRs at those lengths and the pilot report's numbers at those lengths are invalid; rerun with the fix.
- **Pre-launch code review (2026-11-25, standing rule: a subagent bug-tests the code before any cluster launch).** Adversarial tests found no further bug that changes the pilot's measurements (branched = standalone runs for every length incl. the trunk with grad accumulation 2, four lengths, AdamW/Muon, aux and bias balancers; cell independence; NaN injection; snapshot/restore of model, optimizer, counts, fingerprint; schedule and checkpoints; eval sets). Fixed: (1) `metrics.parquet` took its schema from the first row and dropped 16 of 36 columns (all per-layer routing columns and the D1 loss); `metrics.jsonl` (what the analysis reads) was complete, so old parquet files can be rebuilt from it; (2) concurrent jobs writing the same `base/` directory: `write_json_atomic` used one fixed temp name (a second writer's rename failed with FileNotFoundError), and the eval-set `.pt` and `base_arrays.npz` were written in place; new `replace_atomic` (unique temp file + `os.replace`, normal permissions); (3) with grad accumulation > 1 the bias balancer was updated per micro-batch instead of once per optimizer step as in pretraining (latent: the runs use the aux balancer and accumulation 1). Guards: `--lrs` values must differ in their first 3 significant digits (cell directory names), and a cell is skipped only if its existing `result.json` has the same LR, steps and warmup. Tests: `test_metrics_parquet_keeps_every_column`, `test_write_json_atomic_survives_concurrent_writers`, `test_bias_balancer_updates_once_per_optimizer_step_from_summed_counts`, `test_cells_with_colliding_directory_names_are_rejected`. Noted, unchanged: embedding / lm_head AdamW groups keep their built-in weight decay (0.01 / 0.001; same in every cell); `analyze_finetune` stops on a cell with status "diverged" (to handle before the analysis) and lists only seed-42 bases.
- **Pilot rerun launched (2026-11-25, user: rerun both pilots, StarCoderData first, schedule efficiently):** fresh output root `finetune_pilot/` (affected outputs renamed `finetune_pilot_v1_replaybug/`, `finetune_pilot_long_v1_replaybug/`). Seed-42 grids split into 2-LR jobs (3 seeds each, ~30 min), each eligible for `mit_normal_gpu` or `mit_preemptable` (B200, automatic requeue; finished cells are skipped, an interrupted cell reruns), WikiText at lower priority (`--nice`). StarCoderData: AdamW → AdamW, AdamW → Muon and Muon → Muon at ×1/16 … ×4 (7 LRs), Muon → AdamW ×1/16 … ×2 (6); lengths 60 / 240 / 960. WikiText: ×1/16 … ×2 for every pair (6 LRs; the old AdamW → Muon pick was at the top edge); 60 / 240 / 720. Scripts in `/home/hgo/jobs/ft-pilot2/`.
- **Pilot rerun progress, 2026-11-26 00:30.** StarCoderData AdamW → AdamW (except ×2 and ×4, job 30557643) and AdamW → Muon (all 7 LRs) done, Muon → AdamW running. Queue: 30557643 had dropped to `mit_preemptable` priority after an earlier partition change; it now runs first (`partition=mit_normal_gpu`, other pending jobs `nice` 400 for StarCoderData and 500 for WikiText). AdamW → Muon, clean, mean final D1 loss over seeds 1–3, lowest at 60 / 240 / 960 steps: 3.55e-3 (1.5786; 1.77e-3 1.5801) / 1.77e-3 (1.3070) / 8.87e-4 (1.1255). The 60-step winner is at the top of the grid (the bug-free old run had 1.77e-3 ahead by 0.0007, i.e. a tie within noise), so by the edge rule ×8 (7.10e-3) runs: job 30566578 (`ftp2-sc-adamw-muon-x8`, generated by `make_ext_jobs.py` with the same renderer and settings; its sbatch differs from `ftp2-sc-adamw-muon-3` only in name and LR; code unchanged at 1c91504, so no new review). At 240 and 960 steps the clean picks equal the contaminated ones for this pair.
- **Pilot rerun, 2026-11-26 01:30: AdamW → AdamW and Muon → AdamW complete (StarCoderData, clean).** Mean final D1 loss over seeds 1–3; selected at 60 / 240 / 960 steps: AdamW → AdamW 1.31e-3 (1.5944; 6.55e-4 1.5960) / 1.31e-3 (1.3286) / 6.55e-4 (1.1503; 1.31e-3 1.1513); Muon → AdamW 3.28e-4 (1.6546) / 6.55e-4 (1.3586) / 6.55e-4 (1.1640). All interior and the same as the contaminated selection (the bug lowered learning but did not move these picks). Instabilities at 60 steps: AdamW → AdamW 5.24e-3 and Muon → AdamW 2.62e-3 (learning −1.86 / −2.01). Muon → Muon running; AdamW → Muon ×8 (30566578) queued. Pre-launch review of the seed-43/44 main-grid job generation (`finetune_jobs --pair-lr-fractions`) started.
- **Pre-launch review of the seed-43/44 main-grid job generation (2026-11-26, standing rule).** Two subagent reviews (the real 8-job command generated and each job's `scripts.finetune` command run against mock seed-43/44 checkpoints; generated scripts run end to end with fake SCRATCH/POOL). No bug that changes results: each job gets its fine-tuning optimizer's 3B LR × its own pair's fractions, the right base run, checkpoint dir/step and SHA-256, the pilot's branches, seeds, eval and Slurm settings; finetune.py rejects seed-42 metadata, the wrong optimizer or a swapped hash for every s43/s44 base. Fixed: (1) **fine-tuning results were not copied to pool storage**: `PERSIST_LINES` covers only `$SCRATCH/finetune`'s json/jsonl/log/parquet files, so a custom `--out-root` (the pilots) was never copied, and the per-document arrays (`*.npz`) and saved eval sets (`*.pt`) the analysis checks were never copied from any root. `render_finetune_job` now ends with `FT_ROOT=<out-root or $SCRATCH/finetune>; rsync -aH ...` including `*.npz` and `*.pt` (`-H`: decay branches hard-link their shared checkpoint arrays); exit status is still the fine-tuning's. The pilot outputs (`finetune_pilot/`, `finetune_pilot_v1_replaybug/`, `finetune_pilot_long_v1_replaybug/`) were copied to `$POOL/results/` by hand (pool: 1 TB, 2% used). (2) `finetune_jobs.py` LR-fraction checks: a repeated pair, unparsable, non-positive, non-finite fractions, or fractions whose LRs coincide at 3 significant digits (cell directory names) stop with a message, for `--pair-lr-fractions` and `--lr-fractions`; pairs falling back to `--lr-fractions` are named on stderr. Test `test_pair_lr_fractions_reject_bad_input_and_out_root_results_are_persisted`. Notes from the review for the launch: generate one command per dataset (pair fractions are not per dataset); `--branch-tokens 3932160 62914560` (a branch equal to `--train-tokens` is merged away); always pass `--seeds 1 2 3` (default 1–5); the LR fractions in the protocol's main-grid line came from the contaminated pilot and are replaced by the rerun's selection.
- **StarCoderData seed-42 selection after the rerun (2026-11-26 02:50).** Muon → Muon complete: 1.77e-3 (1.5455) / 8.87e-4 (1.2899) / 8.87e-4 (1.1073) at 60 / 240 / 960 steps, interior. With AdamW → AdamW and Muon → AdamW (01:30 entry) and AdamW → Muon at 240 / 960 (1.77e-3 / 8.87e-4), every pick except AdamW → Muon at 60 steps (×8 extension 30566578 pending; ×4 3.55e-3 leads ×2 by 0.0015) is final and equal to the contaminated selection. The bug cost learning (e.g. AdamW → AdamW 6.55e-4 at 960 steps: 1.699 vs 1.689) but moved no pick. Queue: 30566578 given priority over the WikiText pilot (WikiText `nice` 2000; the later submission had lost the age tie-break).
- **Seed-43/44 StarCoderData main grid submitted (2026-11-26, protocol):** 8 jobs 30575171–30575188 (`ftm2-*`, `/home/hgo/jobs/ft-main2/`, commit 6506351, `nice` 2500 so after the WikiText pilot), generated by `finetune_jobs --pair-lr-fractions adamw:adamw=1,0.5 adamw:muon=2,1 muon:adamw=0.25,0.5 muon:muon=2,1 --branch-tokens 3932160 62914560 --seeds 1 2 3 --out-root $SCRATCH/finetune_main`; the sbatch differs from the reviewed pilot jobs only in base run, LRs, out-root and the reviewed pool copy. The AdamW → Muon 60-step pick is added as one more job per AdamW base once ×8 is in.
- **Long StarCoderData pilot resubmitted (2026-11-26):** 4 jobs 30575193–30575196 (`ftl2-*`, seed 42, 3,200-step trunk with 60 / 240 / 960 / 1,920 branches, ×1/×½/×¼ the clean 960-step picks = the same LRs as the cancelled jobs, output `finetune_pilot_long/`, `nice` 3000, 6 h limit). Identical to the cancelled pre-fix scripts apart from the pool copy; code now has the replay fix.
- **StarCoderData seed-42 pilot rerun complete (2026-11-26 03:30).** AdamW → Muon ×8 (7.10e-3, job 30566578, 15 min): D1 1.7363 at 60 steps (learning 1.113, forgetting 2.159) vs ×4 1.5786, so ×4 (3.55e-3) is the interior 60-step pick. All 12 (pair, length) selections are interior; table in HANDOFF §6, cells in `results/e8/finetune_pilot_starcoderdata_summary.json` (84 cells × 3 seeds, now from the clean rerun; adds the seed list). Main grid: AdamW → Muon at 3.55e-3 on seeds 43/44 submitted as 30577249/30577250 (`ftm2x4-*`, same generator, `--pair-lr-fractions adamw:muon=4`; only the Muon jobs submitted). WikiText pilot: AdamW → AdamW complete, picks 3.28e-4 / 6.55e-4 / 6.55e-4 at 60 / 240 / 720 (interior; ×2 2.62e-3 is the worst at every length).
- **WikiText pilot rerun, 2026-11-26 04:30:** 8 of 12 jobs done. AdamW → Muon complete: 8.87e-4 (×1) at 60 / 240 / 720 steps (D1 3.0426 / 2.9249 / 2.8005), interior now that the grid includes ×2 (the contaminated pick sat on the old top edge, the same LR). AdamW → AdamW 3.28e-4 / 6.55e-4 / 6.55e-4 (03:30 entry). The 720-step picks so far equal the LRs of Nazar's unbranched seed-43/44 runs (AdamW → AdamW 6.55e-4, AdamW → Muon 8.87e-4).
- **WikiText seed-42 pilot rerun complete; WikiText main grid submitted (2026-11-26 05:40).** Muon → AdamW 1.64e-4 (3.0265) / 3.28e-4 (2.9336) / 3.28e-4 (2.8246) and Muon → Muon 4.44e-4 (3.0054 / 2.8896 / 2.7701) at 60 / 240 / 720 steps; with AdamW → AdamW and AdamW → Muon all 12 picks are interior (`results/e8/finetune_pilot_wikitext103_summary.json`, 72 cells × 3 seeds). Unstable at the top: Muon → AdamW 2.62e-3 (learning −3.9 at 60 steps). All four 720-step picks equal the LRs of Nazar's unbranched seed-43/44 WikiText runs; checked all 24 (4 pairs × 2 base seeds × 3 fine-tuning seeds): completed, warmup 8, data fingerprint and checkpoint steps identical to the clean seed-42 720-step trunks, commit 60fc9f5 (dirty: local edits to `pretrain_sweep.py` and `finetune.py`, presumably the seed-43/44 pin). They are reused as the 720-step main-grid cells. The 60/240-step cells: 8 jobs 30583206–30583214 (`ftm2-*-wikitext103-*`, 240-step trunk + 60-step branch at every selected LR, `nice` 2500, same reviewed generator; sbatch differs from the pilot's only in LRs, branch list, time limit, out-root and the pool copy). Their constant-phase checkpoints will be compared with Nazar's runs as a reproducibility check of his edited code.
- **Main grids, 2026-11-26 06:30.** StarCoderData seeds 43/44: 7 of 10 jobs done (127 cells), 1 running, 2 requeued. Two preemptions on `mit_preemptable` (30575186 after 5 min, long pilot 30575193 after 2 min): requeued automatically with both partitions kept; the interrupted cell reruns. At the selected LRs the seed-43/44 cells track seed 42: forgetting within ~0.05 (e.g. AdamW → Muon 960 steps 8.87e-4: 0.772 / 0.810 / 0.771 for s42 / s43 / s44), learning offset by a roughly constant amount per base model (Muon s43 ≈ −0.06, AdamW s44 ≈ +0.035). WikiText main grid (60/240) and long pilot queued.
- **Main grids, 2026-11-26 07:30; WikiText reproducibility check passes.** StarCoderData seeds 43/44: 8 of 10 jobs done; the two Muon s44 jobs (incl. requeued 30575186) are pending, so Muon s44 has no complete cell yet. WikiText seeds 43/44: 3 of 8 jobs done, 1 running, 4 pending. The long pilot's two `mit_normal_gpu` jobs started (≈1 h in); its other two are pending. Reproducibility of Nazar's edited code (commit 60fc9f5 + local edits): every completed 240-step WikiText trunk at a pick shared with his unbranched 720-step runs (AdamW s44 → AdamW 6.55e-4 and → Muon 8.87e-4, Muon s43 → Muon 4.44e-4; 9 runs) matches his run at the common constant-phase checkpoints (steps 2–128) to max |ΔD1| ≤ 6.4e-4 and |ΔD0| ≤ 2.8e-3 nats, i.e. GPU nondeterminism. Reuse of his 720-step runs stands; the remaining pairs are checked as their jobs finish (`/home/hgo/jobs/wt_repro.py`).
- **2026-11-26 08:30: WikiText reproducibility check complete for the done jobs; long pilot half done.** Queue: StarCoderData Muon s44 (30575186, 30575188) and WikiText AdamW s43 (30583206) running, the rest of both main grids done; long pilot AdamW-fine-tuning jobs 30575193/30575195 running (the Muon-fine-tuning ones finished in 1 h 46–52 min). Reproducibility: all 24 shared-LR 240-step WikiText trunks done so far (every pair on both base seeds bar one AdamW s43 seed) match Nazar's 720-step runs at steps 2–128 to ≤ 2e-3 nats D1, except Muon s44 → Muon 4.44e-4 seed 2: +0.0096 D1 / +0.0065 D0 at step 32 only (≤ 1e-4 at 16, 64 and 128), a transient divergence in one run, not a systematic code difference. (Data fingerprints of 240- vs 720-step runs differ by construction: the fingerprint covers all steps run; the step-2–16 losses agree to 1e-4.) Long pilot, Muon fine-tuning (seed 42, mean of 3 seeds; the 60/240/960 branches reproduce the clean pilot, e.g. AdamW → Muon 8.87e-4 at 960 steps 1.724/0.771 vs 1.724/0.772): learning / forgetting at 960 / 1,920 / 3,200 steps, AdamW → Muon 8.87e-4 1.724/0.771, 1.800/0.942, 1.850/1.088; Muon → Muon 8.87e-4 1.698/1.110, 1.769/1.299, 1.815/1.455. The lowest-D1 LR is the 960-step pick (top of this ×¼–×1 grid) at every length for both pairs, so for Muon fine-tuning the optimal LR does not fall with length up to 3,200 steps. Learning gains shrink (+0.07–0.08 per doubling 960 → 1,920, +0.05 for 1,920 → 3,200) while forgetting keeps rising (+0.15–0.19 per step up in length). The AdamW fine-tuning half is pending.
- **2026-11-26 09:30: both seed-43/44 main grids complete.** StarCoderData (10 jobs) and WikiText 60/240 (8 jobs): every cell at the selected LRs has 3 completed seeds on s43 and s44 (no diverged or partial cells after the requeues). The last WikiText job (AdamW s43) completes the reproducibility check: all 36 shared-LR 240-step trunks match Nazar's 720-step runs at steps 2–128 (one transient, 08:30 entry). Long pilot: AdamW-fine-tuning jobs 30575193/30575195 running (~1 h in). `analyze_finetune` extended for the main grid (`--bases`, `--lr-selection` = reuse the seed-42 analysis's picks, diverged runs count as the worst LR, duplicate-run and warmup/decay checks, contrast pooled over base seeds); pre-run subagent review in progress, not committed yet.
- **`analyze_finetune` for the main grid (2026-11-26, reviewed).** New options: `--bases` (any pinned base runs; default the seed-42 pair) and `--lr-selection <analysis.json>` (protocol: seeds 43/44 reuse the seed-42 pick of each (pretraining, fine-tuning) optimizer pair at that dataset and length; the source must have selected on the seed-42 bases with the same seeds and evaluation sets, and the seed-42 runs found must reproduce its mean final D1 loss, so another copy of the seed-42 runs cannot be swapped in). Runs with status "diverged" now load: an LR with a diverged seed counts as the worst (mean D1 `null`) and is never selected; a diverged run at a selected LR is an error. A (base, optimizer, seed, LR) cell found under two roots is an error (Nazar's root still holds his contaminated seed-42 runs). Warmup and decay steps must agree across runs. Output adds `pooled_contrasts` and `bootstrap.pooled_mismatch_ci` (mean penalty over the base seeds of each pretraining optimizer; the bootstrap resamples fine-tuning seeds and documents but holds base runs fixed, so report the per-base spread beside it). Plots handle any number of bases. Subagent review (standing rule): seed-42-only output identical to the previous version (bit-identical bootstrap), six-base contrasts and pooled CIs equal hand-computed values, LR matching across roots exact (power-of-two fractions); its two gaps (source selection not tied to seed 42 / to the same runs) are closed above. Tests: `test_main_grid_reuses_the_seed42_lrs_on_every_base_and_pools_the_contrast`, `test_a_diverged_seed_makes_its_lr_the_worst_and_never_selected`, `test_runs_with_different_warmup_or_decay_are_rejected`. (Locally `test_base_train_smoke.py` fails on unchanged code too: the venv lacks `setuptools`, which inductor needs.)
- **First main-grid analyses (2026-11-26 ~10:15, no ℓ0 yet).** `/home/hgo/jobs/run_analysis.sh` (cluster checkout pulled to f4e814e; only analysis/docs changed since the running jobs' 6506351): for each dataset and length, `analyze_finetune` on the seed-42 pilot (`analysis/<dataset>-<T>-pilot/`), then on all six bases with `--lr-selection` of that pilot analysis (`analysis/<dataset>-<T>-main/`) under `$SCRATCH/analysis/` (copied to `$POOL/results/analysis/`). WikiText 720 reads Nazar's s43/s44 runs through a symlink staging root (`analysis/staging_nazar_wt/`) so his old seed-42 runs stay out. Every check passed (evaluation sets, data order per seed, warmup/decay, seed-42 runs reproducing the pilot's mean D1, no diverged runs). Pilot picks equal the HANDOFF tables (all interior). Runs: StarCoderData 138 per length (84 pilot + 54 seed-43/44), WikiText 108 (60/240) and 96 (720: 72 pilot + Nazar's 24). Common D1-learning support (the largest admissible ℓ0) over the selected cells of all six bases, nats/token: StarCoderData 1.095 / 1.375 / 1.576 at 60 / 240 / 960 steps (seed 42 alone: 1.148 / 1.445 / 1.641); WikiText 0.132 / 0.227 / 0.335 at 60 / 240 / 720.
- **Long StarCoderData pilot complete; ×2 edge extension submitted (2026-11-26 10:30).** All 60 cells (4 pairs × 3 LRs × 5 lengths) have 3 completed seeds (jobs 1 h 46 min – 1 h 55 min). Lowest mean final D1 loss: at 1,920 and 3,200 steps every pair picks ×1 the 960-step pick, the top of this ×¼–×1 grid, so by the edge rule ×2 runs for every pair: jobs 30599324–30599327 (`ftl2x-*`, `/home/hgo/jobs/ft-long2x/`, generated by `make_long_ext_jobs.py` with the reviewed `render_finetune_job`; each sbatch differs from the reviewed `ftl2-*` one only in job name, time limit 2.5 h and LR = exactly 2× the top LR: AdamW fine-tuning 1.31e-3, Muon 1.77e-3; fine-tuning code unchanged since 6506351, so no new review; `mit_normal_gpu,mit_preemptable --requeue`). Their 60–960-step branches replicate pilot cells; ×2 lost to ×1 at 960 steps for every pair in the pilot (AdamW → AdamW by only 0.001). The lead of ×1 over ×½ shrinks with length (mean D1 gap at 960 / 1,920 / 3,200 steps: AdamW → AdamW 0.031 / 0.025 / 0.021, AdamW → Muon 0.032 / 0.024 / 0.018, Muon → AdamW 0.013 / 0.009 / 0.007, Muon → Muon 0.016 / 0.009 / 0.004), i.e. the optimum is drifting down, not up. At ×1, learning / forgetting at 960 / 1,920 / 3,200 steps: AdamW → AdamW 1.699/0.695, 1.775/0.836, 1.825/0.968; AdamW → Muon 1.724/0.771, 1.800/0.942, 1.850/1.088; Muon → AdamW 1.642/1.174, 1.719/1.341, 1.770/1.453; Muon → Muon 1.698/1.110, 1.769/1.299, 1.815/1.455. Each doubling past 960 steps adds ~0.05–0.08 nats of learning and ~0.11–0.19 of forgetting. The ×½ cells forget much less for a little less learning (e.g. Muon → Muon 3,200 steps: ×½ 1.812/0.946 vs ×1 1.815/1.455).
- **Long StarCoderData pilot final (2026-11-26 11:30).** ×2 extension 30599324–30599327 done (37–38 min each); all 80 cells have 3 completed seeds (`results/e8/finetune_pilot_long_starcoderdata_summary.json`, same format as the pilot summaries). At 1,920 and 3,200 steps ×2 loses to ×1 for every pair, so the picks are interior and equal the 960-step picks: AdamW → AdamW 6.55e-4, AdamW → Muon 8.87e-4, Muon → AdamW 6.55e-4, Muon → Muon 8.87e-4 (mean D1 ×1 vs ×2 at 1,920 / 3,200: AdamW → AdamW 1.0745 vs 1.0803 / 1.0244 vs 1.0323; AdamW → Muon 1.0498 vs 1.0601 / 0.9997 vs 1.0142; Muon → AdamW 1.0861 vs 1.1052 / 1.0351 vs 1.0531; Muon → Muon 1.0360 vs 1.0584 / 0.9901 vs 1.0168). The optimal LR therefore holds from 960 to 3,200 steps for every pair (it fell or held from 240 to 960). Replication: the ×2 trunks' 60/240/960-step branches equal the pilot's ×2 cells to ≤ 0.004 D1 except the two cells known to be unstable at 60 steps (AdamW → AdamW 1.31e-3: 1.5829 vs 1.5944; Muon → AdamW 1.31e-3: 1.9698 vs 2.0233). (The long pilot's 60/240-step "edges" are irrelevant: those lengths are selected on the pilot's wider grid.)
- **Handoff for the next agent (2026-11-26 13:45, user).** Hourly check-in loop stopped (nothing running; work waits on the main-length and ℓ0 decisions). HANDOFF.md rewritten for a fresh agent: one-paragraph state, updated status table, output locations (clean vs invalid roots, Nazar's root and the staging root, helper scripts in `/home/hgo/jobs/`), the replay bug as history, final LR-selection table for every dataset and length, main-grid / long-pilot / analysis results, next steps (user decisions, analysis with ℓ0, seed-43/44 3,200-step jobs only if a longer main length is chosen, with the generator command dry-run checked, report update), cluster notes (multi-partition requeue submission, SSH control socket) and the standing review rule.
- **Reports in the repo (2026-11-26, user).** `reports/` holds Markdown snapshots of the three Claude artifacts the docs link to: `pretraining_summary.md` (pretraining summary doc, rev 6), `finetune_pilot_report.md` (fine-tuning pilot report, rev 28; its chart is replaced by a pointer to `results/e8/finetune_pilot_starcoderdata_summary.json`) and `tracker.md` (tracker dashboard, generated from its store; stale since 2026-11-24). `reports/README.md` lists sources and how current each is.
- **Report charts as PNGs (2026-11-26, user: charts are rendered as PNGs in their generators' output folders and linked from `reports/`).** New `scripts/plot_finetune_pilot.py`: from a pilot summary JSON, final learning and forgetting against the LR (log axis), one column per optimizer pair, one line per length (ordinal blue ramp plus distinct markers), rings at the selected LR (lowest mean final D1 loss), diverged cells (learning < 0) drawn as × at the plot edge and listed under the chart; writes `results/e8/figures/<summary>_lr.png`. Rendered for StarCoderData (`results/e8/figures/finetune_pilot_starcoderdata_lr.png`, the clean 84-cell rerun) and linked from `reports/finetune_pilot_report.md` in place of the doc's interactive chart. Test `tests/test_plot_finetune_pilot.py`.

- **Verified before/after pilot comparison (2026-11-26).** Compared the old StarCoderData summary at ed76421 with the clean rerun and reconstructed the old WikiText seed-42 summary from Nazar’s archived 180 completed runs, verifying identical D0/D1 hashes across old and clean best-fit evaluations. 22/24 LR winners agree; the StarCoderData AdamW → Muon 60-step change is an unaffected near-tie, and a second changed winner was previously omitted: WikiText Muon → AdamW at 240 steps, 1.64e-4 → 3.28e-4 (old D1 2.9421 vs 2.9442; clean 2.9345 vs 2.9336). Both corpora retain all longest-horizon winners. Added full endpoint comparison to reports/finetune_pilot_report.md; fixed HANDOFF.md and preserved the old WikiText summary in results/e8/archive/ (diagnostic only; 240/720 invalid).

- **Long WikiText pilot approved and submitted (2026-11-26 15:12 EST).** Harry confirmed seed-42 only and all tested lengths in the endpoint report. Initial three-point grid (×1, ×½, ×¼ of selected 720-step LR), seeds 1–3, 60/240/720/1,920/3,200 steps. Jobs 30622317/20/21/22 generated with unchanged reviewed script; all four sbatch diffs and shell syntax checked against the StarCoderData long pilot. Multi-partition submission with requeue; no active jobs from either collaborator before submission. Output root `finetune_pilot_long_wikitext103/`; jobs in `/home/hgo/jobs/ft-wt-long/`. No additional pretraining seeds required at this stage. Final matched-learning analysis still requires the predeclared target.

- **Endpoint learning–forgetting report (2026-11-26).** New `reports/finetuning_mismatch_endpoints.md` with all available tested lengths, raw per-seed and aggregate tables, and descriptive interpretation before selecting ℓ0. Extracted 216 selected main-grid endpoints and 24 selected StarCoderData long pilot endpoints from ORCD into `results/e8/finetune_endpoint_runs.csv` (explicit source paths, no replay-bug results). `scripts/plot_finetune_endpoints.py` generates the PNG; between-base SDs for main-grid points, within-base fine-tuning SDs for seed-42-only open/dashed points anchored at seed 42. Seven unit tests pass and independent subagent review verified all seed-42 means/LRs against the pilot summaries. WikiText long points pending.

- **W&B tracking requirement (2026-11-26, Harry).** AGENTS.md now requires all experiment runs to be logged and organized. Existing W&B project `hgo-mit/nanochat`: 21 previously online pretraining runs grouped and tagged by sweep/transfer/main; renamed the older superseded AdamW seed-42 display name to `e8-xfer-adamw-lr0.000651-s42` without recreating it. Two offline sweep runs did not appear after native sync; backfilled their saved JSONL/eval history under the original IDs and verified 23 online pretraining runs. Fine-tuning had not used W&B, so `scripts/log_finetune_wandb.py` backfills only aggregate scalar metrics and whitelisted scientific metadata, with stable IDs, source digests, labels, atomic ledger, and offline fallback. Actual canary verified config/summary and all eight checkpoint steps via online API; API reads can lag and `scan_history(keys=['step'])` is required. Existing branch backfill underway from local private mirrored result/config records, archives separately marked invalid. Future job generator invokes the logger after training (no changes to model, optimizer or data stream); pretraining launcher now sets group/job type/tags. 44 targeted unit tests pass; independent subagent review verified real-record dry runs and integration failure paths. Current long WikiText jobs continue unchanged.

- **W&B historical backfill verified (2026-11-26).** All 23 pretraining runs present with organized groups; the two recovered offline sweep histories each contain 22 recorded steps. Verified W&B stable IDs, matching configuration digests, completion markers and tags/groups for 966 clean fine-tuning records (468 pilot, 258 main including Nazar's 24, 240 long StarCoderData), 469 archived records (126 hgo old pilot, 288 Nazar old pilot, 54 old contiguous-eval, 1 old long pilot), and the first 39 finalized long WikiText branches. All upload processes exited successfully; sampled checkpoint histories verify in each group. Continuing incremental upload of new long WikiText branches. The local mirrored metadata and upload ledger are private under gitignored `.codex/wandb-backfill/`.

- **Long WikiText pilot first edge extension (2026-11-26).** AdamW-pretrained arms favor lower LR at long horizons: at 1,920 steps AdamW fine-tuning ×¼ reaches learning/forgetting 0.4006/0.3018, and Muon fine-tuning ×¼ 0.4012/0.3441; both are low-edge winners. The original 720-step LRs overfit sharply at 3,200 (0.0916/1.2206 and −0.1246/1.6357, respectively). Submitted ×⅛ extensions as jobs 30631324/30631325 (8.19e-5 and 1.11e-4; `ft-wt-long-x8/`, `nice=500`, same branches and output root). New reviewed generator includes W&B sync at job end; training code unchanged from 6506351. First 720-step branches match the original run fingerprints and losses within expected GPU variance; Muon-pretrained initial jobs queued.

- **Long WikiText initial grid and first edge extensions complete (2026-11-26, hourly check).** Muon-pretrained ×⅛ extensions 30646301/30646302 also finished. All 240 branch results complete and verified present in W&B (matching digests and groups). At 1,920 steps all selections are interior: AA 1.64e-4 (L/F 0.4006/0.3018), AM 2.22e-4 (0.4012/0.3441), MA 1.64e-4 (0.3763/0.3621), MM 1.11e-4 (0.3843/0.2895). At 3,200 steps every ×⅛ point is the lowest-D1 grid edge; further ×1/16 points submitted as 30652107/09/13/15 (`ft-wt-long-x16/`, respectively AA 4.10e-5, AM 5.55e-5, MA 2.05e-5, MM 2.77e-5). No failures or preemptions. Hourly checks requested by Harry; continue until bracketed.

- **Long WikiText second edge extension progress (2026-11-26, hourly check).** AA ×1/16 lost at 3,200 steps, so the ×⅛ winner 8.19e-5 (L/F 0.3901/0.3207) is interior. AM ×1/16 narrowly wins at 3,200 (L/F 0.3833/0.2789 vs ×⅛ 0.3796/0.3739), so ×1/32 (2.77e-5) submitted as 30659709 (`ft-wt-long-x32/`; only AM, same reviewed generator and branches). Muon-pretrained ×1/16 jobs still running. 280 finalized branches; all completed jobs successful. Current W&B refresh underway.

- **Replay-bug effect versus seed spread (2026-11-26, Harry requested numerical tables).** 414 paired pre-fix/clean individual branch results at identical seed/LR/length, 138 three-seed groups. Recomputed sample SDs consistently from the individual saved results. Among affected lengths, 90/92 common-LR group learning shifts and 86/92 forgetting shifts exceed one pooled within-cell SD; at 60-step unaffected controls, only 1/92 metric-by-group shifts exceeds one SD. All 48 paired seed comparisons at the 16 original winning-LR affected groups improved both learning and forgetting after fix. Step-256 distortion is especially large (WikiText AM +0.7558 learning, −0.6302 forgetting after fix, 104/56 pooled SD; MM +1.0700/−0.9345). New `reports/finetune_replay_bug_impact.md` includes full endpoints and checkpoint-window tables; descriptive ratios, not formal significance tests.

- **Global checkpoint registry (2026-11-26 21:54 EST, Harry).** `CHECKPOINTS.md` maps all known experiment and legacy paths across hgo and ndrugov, distinguishing actual saved weights from evaluation NPZs. `scripts/build_checkpoint_registry.py` generated `results/checkpoint_registry/{runs,checkpoints}.csv` from actual ORCD directories, including scratch/pool mirrors, invalid/unaffected archive labels and unfinished branches; 7 tests and independent review passed. Snapshot: 1,801 run/reference records (23 scientific pretrain, 1,742 scientific or archived FT directories, 7 Nazar legacy verification, 29 shared base evaluations); 18,241 step records, 86 actual models, 18,122 FT eval arrays. All 1,266 valid-stage FT directories link to existing base model weights. Nazar's top-level scratch listing is denied; documented project roots are readable and all covered. AGENTS.md requires refreshing this registry after important run batches/path changes.

- **Long WikiText pilot complete (2026-11-26 ~22:33 EST).** All 13 Slurm jobs completed 0:0 (13.02 B200-hours); 315 branch results, 105 LR/pair/length cells. At 1,920 selections AA 1.638e-4, AM 2.218e-4, MA 1.638e-4, MM 1.109e-4; at 3,200 AA 8.192e-5, AM 5.546e-5, MA 4.096e-5, MM 5.546e-5, all interior. Last AM ×1/32 loses. Selected 3,200 L/F respectively 0.39013/0.32072, 0.38327/0.27894, 0.36718/0.29398, 0.37317/0.31515; every arm learns less than at 1,920 even after LR tuning, unlike StarCoderData. At 720-step LRs all four overfit sharply at 3,200. Checks: all length/seed fingerprints paired, fixed evaluation/base hashes, 144 shared-LR short branches match (48 at 720; max ΔL 0.00134, ΔF 0.00337). Reviewed analysis script without ell0 reproduces picks, seed-42 common support 0.374261/0.366772 at 1920/3200. Verified all 315 W&B IDs/digests/markers and sampled checkpoint history. Refreshed global registry: 1816 run/reference records, 18419 step records, 86 model weights, 18300 FT snapshots; no active scientific branch directories. Final `results/e8/finetune_pilot_long_wikitext103_summary.json`; updated endpoint CSV (264 rows) and report/figures. No jobs running for either author. Hourly check-ins stop; main horizon and ℓ0 remain unagreed.

- **StarCoderData-only long main grid (2026-11-26, Harry confirmed scientific intent and plan).** Replicate 1,920/3,200-step seed-42 LR selections on all four seed-43/44 checkpoints, both FT optimizers, three paired FT seeds; no WikiText training or extra LR sweep. Started eight jobs 30673385/87/88/89/90/91/94/95 in `ft-main-long/`, `mit_normal_gpu,mit_preemptable` with requeue. All eight generated scripts verified for pinned base/step, selected LR, dataset, paired seeds, branch lengths and W&B stage/filters; no changes to reviewed training code. Separate root `finetune_main_long`, 48 new long endpoints and 72 repeat short branches. Monitor hourly, validate and analyze without ℓ0, refresh report and checkpoint registry.

- **StarCoderData long main grid scientifically complete (2026-11-27 ~02:28 EST).** All 120 branch `result.json` records completed, 48 new selected long endpoints and 72 short replication controls. All 1,368 evaluation NPZs in scratch and pool; 120 online W&B records verified (IDs, digests, markers, groups, spot-checked history). All 15 length/seed fingerprints paired; 72 short-run identity checks passed. Median 960 repeat |ΔL|/|ΔF| 0.00021/0.00399; largest ΔF 0.03886 (Muon s43 → AdamW FT seed1; differences precede replay). Six-base no-ℓ0 analyses at 1,920 and 3,200 pass (72 records, 36 selected at each); common support 1.65454/1.70389. Full-replication mean L/F at 3,200: AA 1.8379/0.9841, AM 1.8643/1.1058, MA 1.7516/1.4379, MM 1.7979/1.4283. New `reports/starcoderdata_long_main_report.md`, combined report and figure updates, endpoint CSV now 312 rows. Registry refreshed: 1940 run/reference records, 19791 step records. Seven jobs confirmed successful in sacct; last 30673395 training, W&B and copied files complete but sacct remains RUNNING and squeue fails to contact Slurm controller; final scheduler accounting unconfirmed. No further compute required for the requested extension; WikiText long remains pilot-only. Main length and ℓ0 remain undecided.

- **Raw fine-tuning validation trajectories (2026-11-27).** Delegated extraction and plotting and obtained independent review. Enriched the 312 selected clean endpoints with absolute D0/D1 NLL and baseline losses; extracted 3,456 saved checkpoints plus 312 exact step-zero rows into `results/e8/finetune_validation_trajectories.csv`. Verified identities and endpoints against both authors' local result/config mirrors, all five horizons and eight optimizer-pair/corpus figures, and hierarchical sample SD (three base means for replicated cells, three FT seeds for long WikiText pilot only). All 15 trajectory and endpoint tests passed. See `reports/finetune_validation_trajectories.md` and amended `reports/finetuning_mismatch_endpoints.md`. Next-token top-1 accuracy was not logged and cannot be reconstructed from stored NLL or evaluation snapshots; no training was launched. D1-only common support across every tested horizon is 1.095406 (StarCoderData) and 0.132103 (WikiText); proposed interior all-horizon targets 1.0 and 0.12 nats/token respectively remain unagreed. No matched-learning forgetting contrast or router inference computed.

- **Matched-learning endpoint and within-run analysis (2026-11-27; Harry confirmed distinct targets).** Recorded estimands and targets in PRETRAINING_PROTOCOL before contrast computation: endpoint SC 1.50/WT 0.25, within-run SC 1.00/WT 0.12. New `scripts/matched_learning.py` minimizes piecewise-linear forgetting over every eligible vertex/crossing, retaining actual attained learning and source brackets; 16 supported cohort/horizon groups, 216 paired contrasts, 432 selections. Fully replicated endpoint penalties (AdamW-start/Muon-start) SC +0.15748±0.03852/+0.25915±0.02415, WT +0.02128±0.00201/+0.05176±0.00297 nats/token (SD across base means). Within-run sign reversals at SC Muon-start 60 and WT AdamW-start 240/720; separate WT seed42-only long cohort. All seven new tests and 22 combined tests passed; independent reviewer reproduced all primary/sensitivity/overlap values to floating-point precision. Report `reports/matched_learning_analysis.md`, four figures, exact CSVs under `results/e8/matched_learning/`. No new training or document-bootstrap/replay inference. AGENTS and private memory now explicitly require presenting alternative scientific interpretations and resolving intent/details through focused questions.

- **Other-E design review (2026-11-27; proposal only).** Subagent reviewed paper/protocol/code and wrote `reports/sparsity_extension_plan.md`, including fixed-active vs fixed-total/exposure alternatives, E1 dense-control z-loss and top-two-margin blockers, E-aware sweep/checkpoint/analysis changes, replication and common-support design, per-E compute estimates and collaborator coordination. No new experiments were approved, no code for the sparsity extension implemented, and no runs launched. Await Harry's scientific-design decisions.

- **Matched-learning presentation (2026-11-27).** At Harry's request, report the four optimizer-pair minimum-forgetting F(ℓ0) means/SDs as the headline for both estimands, with the paired mismatch penalties as a secondary comparison. Added `primary_forgetting.png` and a regression test for the four-arm plot mapping. No changes to the targets, selections, numerical results, or experimental evidence.

- **Dense-control design decision (2026-11-27).** Harry agreed to an explicit E=1 flag disabling the router auxiliary and z-loss contributions while retaining the one-expert SwiGLU implementation. Recorded in PRETRAINING_PROTOCOL and the sparsity design proposal. No flag implementation or experiment launch was requested in this design discussion; remaining sparsity, tuning, replication and resource-allocation choices await agreement.

- **Sparsity extension scope and LR selection (2026-11-27).** Harry chose pretraining seed 42 first, the original three-horizon FT pilots, and independent LR fits per architecture/optimizer/task analogous to E=8. The earlier cross-E joint LR-regression proposal is superseded for selection; per-cell 0.5B local fits and 3B transfer checks are retained. Updated protocol and design proposal. No new jobs or code changes in this discussion.

- **Cross-sparsity pilot implementation and launch (2026-11-27 15:25 EST).** Harry approved E1/4/16 seed-42 independent LR tuning, three-horizon FT, E1/4 hgo priority and E16 hgo if unclaimed. Implemented reviewed E-aware pretrain/FT generators, actual SHA pin manifest and transfer-center reuse, dense flag and null routing metrics, W&B + registry roots, support-only exporter and restart-safe Slurm coordinator. 186 distinct regression tests passed plus independent dry-runs, actual tiny pinned E1 FT and code review. Pinned cluster checkout 909d98b (`/home/hgo/nanochat-mismatch-sparsity-909d98b`). Submitted E1 smoke 30735417/19, E4 30735420/21, unclaimed E16 30735426/28 at nice 1000; CPU coordinator IDs 30735438/39/40. All PENDING Priority at initial check; workflow state `/home/hgo/jobs/sparsity-20261127/e<E>/state.json`. No new scientific results yet; normal-only pretraining avoids unsafe blind requeue, FT may use preemptable. See reports/sparsity_launch_report.md. No longer horizons or other pretraining seeds launched.

- **First cross-E GPU gate completed (2026-11-27 15:34 EST).** E1/E4 smoke jobs all COMPLETED 0:0, finite validation and heldout bpb, E1 zero aux/z coefficients and E4 .01/.001; W&B finished verified (ufg62dyj, tpyxd8c9, 06z62hd0, wmmcfzn6). All three CPU coordinators running. E1 auto-submitted 30735929/30, both scientific sweep jobs running with verified online first cells nereyxnf/1oe7miru; E4 auto-submitted 30736231/32, pending. E16 smoke remains lower-priority pending due current GPU allocation. Registry refreshed: 1946 run records, 19795 checkpoints (four verification-only model checkpoints, two active sweep records). No scientific sweep selection yet.

- **E1 0.5B LR sweep milestone (2026-11-27 17:14 EST hourly check).** 10/10 completed, W&B 10/10 finished, both grid minima interior. Local vertex AdamW 1.645416e-3, Muon 3.143392e-3; provisional 3B rates 9.273228e-4/1.771551e-3. Six 3B checks queued automatically by coordinator (30743795/96/97/98/43800/43801); E4 sweep 4/10 with two running, E16 lower-priority smoke queued. No failures. Report and exact selection in reports/sparsity_e1_pretraining_lr_sweep.md and results/e1/lr_selection.json. Registry refreshed 1960 runs/19809 step records. Hourly monitoring continues.

- **E4 0.5B LR sweep milestone (2026-11-27 18:14 EST hourly check).** 10/10 completed, W&B 10/10 finished, both minima interior. Local LR vertices AdamW 1.145145e-3, Muon 1.560277e-3; provisional 3B 6.453803e-4/8.793402e-4. Six 3B checks queued (30750304/05/06/07/08/10). E1 two transfer checks running online and four queued; E16 smoke lower priority. Registry 1966 runs/19816 step records. New report and selection JSON; all three cohorts healthy.

- **FT actual-state retention request and reviewed implementation (2026-11-27 22:20 EST).** Harry requested all useful intermediate FT weights and optimizer state, E8 retraining deferred. Standing rule recorded in AGENTS/private memory (b342326). Reviewed measured-checkpoint retention modes, atomic/model/optimizer files, branch-shared hardlinks, distinct attempt metadata, preserved interrupted archives, new D1 hard IDs and actual-state registry. Pool mirrors metadata/eval only; no automatic large weight mirroring. Combined 99 targeted tests passed, independent reviewers verified actual CPU model/optimizer load and replay equivalence. Actual personal quota ~610 GB scratch + 976 GB pool remaining; all-trial full states ~21.5 TB measured / ~19.15 TB periodic 60 steps, so combined storage insufficient; user requested full state and use both tiers, actual scope/allocation still unresolved. No FT jobs launched with either policy, no pruning or retransmission. Cancelled only old CPU coordinators 30735438/39/40 at 22:09; GPU pretraining continued. Resumed same ledgers on 2921362 with reviewed `--hold-ft` gate (30772131/37/38). E1 initial six 3B checks completed, AdamW edge extension required, E4 transfers running, E16 queued. See reports/finetune_checkpoint_storage_plan.md. Hourly check-ins continue.

- **Rich FT evidence approved and validated (2026-11-27 22:44 EST).** Harry chose no binary states for initial pilots due actual quota, exact all-scored-token soft summaries with deterministic fixed 8192 raw fp32 logits sample per D0/D1, and deferred selected-LR full-state reruns. Implemented exact layer/doc sums/sumsq, soft expert sums, histograms for seven stats, aligned transient base logp, full D0/D1 hard IDs, scored flip-cause counts alongside historical fields, W&B scalar summaries, quota reservation checks, a reusable first approved GPU canary and verification gate. 408 passed/13 skipped whole repo suite after restoring missing local setuptools (legacy compiler dependency), independent subagent reviews passed; no new training launched. User imported collaboration framework in local commit e92397f; at the time awaiting clarification of the framework transition. Harry subsequently clarified existing project norms supersede the kit; no additional ratification or exclusive launcher requirement. Existing pinned pretraining-only coordinators continue. See reports/finetune_rich_router_capture.md.

- **Collaboration framework clarification and FT deployment (2026-11-27 22:53 EST).** Harry explicitly confirmed existing project norms supersede the kit, no joint ratification and either author can launch on their own approved account. Framework revised in a4a96ec; 9 CLI regression tests passed, independent review completed. Rich router implementation committed in a7e06a7 and shared. Read-only collaboration status shows no open messages. Verified pinned worktree imports; replaced only CPU coordinators 30772131/37/38 with 30777015/60/61, retaining GPU jobs and durable ledgers. Explicit none retention, raw fixed 8192-token logits sample, rich summaries and verification gate; pending first GPU canaries after pretraining. No personal watcher or delegation settings changed. Hourly monitor continues.

- **Initial E1 3B transfer evidence (2026-11-27 23:19 EST).** Cross-E pretraining comparison in reports/sparsity_pretraining_progress.md, exact E1 check and interim selection JSONs under results/e1/. E1 Muon selected at transferred 1.771551e-3 (vertex 2.022075e-3, +0.191 octave); AdamW best ×2, pending ×4; E4 two checks online, E16 smoke queued. No new compute or scientific design change.

- **E1/E4 bases complete; E16 short sweep complete (2026-11-28 09:20 Eastern).** E1/E4 AdamW full-budget vertices 1.686938e-3 / 1.280261e-3 used for fresh bases, Muon transfer centers 1.771551e-3 / 8.793402e-4 reused and pinned. Both FT rich-capture gates passed; E1 214/360 saved branches (180 synced to W&B), E4 3/360 and grid queued. E16 interior short fits 1.122721e-3 / 1.603910e-3, provisional 3B transfer and first of six checks complete. See reports/sparsity_pretraining_and_ft_launch.md.

- **E1 initial fine-tuning grid complete (2026-11-28 11:22 Eastern).** 360/360 completed and W&B verified; 60 records per horizon, no divergence. WikiText optima all interior; three StarCoderData pairs at upper edge across all three horizons. Three jobs queued (30842994/95/97) covering 27 further branches at 2×. E4 42/360, two active jobs; E16 1/6 transfer. All coordinators healthy. Nazar has an independent E8 LR calibration running; its purpose has not been recorded on the shared branch. See reports/sparsity_e1_initial_finetune_grid.md.

- **Nazar E8 unified pilot identified (2026-11-28 11:47 Eastern).** Local branch e8-sparsity-pilot commit 9e5dd2f explicitly enables strict five-point pilot and full rich-router capture for E8. Ten short sweeps completed; independent fitted rates 1.125853e-3 and 1.556706e-3, near original E8. Six 3B checks active/queued, separate public scratch root, W&B offline artifacts for ten sweep runs. Intended integration with original E8 results awaits Nazar clarification. See reports/nazar_e8_sparsity_pilot.md and results/e8/nazar_sparsity_pilot/lr_selection.json.

- **Nazar E8 independent pilot stopped (2026-11-28 13:05 Eastern).** His account cancelled coordinator 30837098 and four remaining transfer jobs. Two AdamW trials completed (0.928552 and 0.918087 val bpb at half/center transferred rates respectively), matching original E8 closely. No final new LRs or new E8 FT runs; cancellation reason unrecorded. See updated reports/nazar_e8_sparsity_pilot.md.

- **Nazar confirmed E8 rationale (2026-11-28 13:42 Eastern).** Via M-20261128-184246-nazar, explained earlier agent mistakenly repeated E8; the stop followed checking original runs and near-identical new evidence. They recommend existing E8 bases, leave duplicate offline histories unsynced unless scoped separately, report two available B200s and offer E4/E16 handoff. Harry informed; no handoff yet.

- **E16 allocation handoff and persistent collaboration watcher (2026-11-28 14:04–14:16 Eastern).** Harry approved offloading remaining E16 to Nazar's two available B200s, in parallel with hgo E1/E4. Cancelled the hgo E16 coordinator 30777061 and five strictly pending transfer jobs 30821468/73/76/77/78; completed 30821467 and all prior E16 results retained. Sent ownership request M-20261128-190453-harry with source evidence, pinned code and reuse method. User also required persistent agent message reception on both sides. Reliable watcher/receipt implementation with bounded retry, concurrent handlers, atomic local notes and read-only Codex adapter, 24 tests and independent review; installed and enabled hgo local user service with linger and healthy 15-second poll. Await Nazar confirmation of handoff and watcher.

- **E16 handoff and counterpart watcher verified (2026-11-28 15:43 Eastern).** Nazar coordinator 30865260 active at pin a7e06a7, reuses 13 completed read-only hgo directories and prior smoke/sweep ledgers. Five new normal-priority transfer jobs 30865287/95/98/300/305 queued. Nazar watcher 30866207 running, auto acked both handoff and watcher requests; 3-day walltime, requeue enabled. Harry local service healthy and synthetic end-to-end real Codex receipt test passed. Await reverse message and renewal details.

- **Bidirectional automated message delivery verified (2026-11-28 16:03 Eastern).** Nazar confirmed E16 frozen data and exact seed-42 selection, storage headroom, completion-ledger reuse; watcher 15s polls, crash restart, requeue and 68h renewal. Harry local watcher automatically read/closed two real replies in 21–32 seconds. NFSv4 watch-status lock portability and auto-reply resolution-race fixes, 26 tests pass.

- **First E1 FT edge extension complete (2026-11-28 16:22 Eastern).** All 27 extra branches and prior 360 W&B verified. Every 240/960 StarCoderData winner now interior; 60-step AdamW→Muon and Muon→Muon select 2× upper edge. Two 4× jobs 30870527/30 queued, 18 branches. E4 274/360 completed and 270 synced. Nazar E16 two AdamW transfers running, three Muon queued; four GPU slots across accounts now active.

- **E4 initial FT grid complete (2026-11-28 17:49 Eastern).** 360/360 complete, W&B all verified, 60 runs/horizon, zero divergence. Three SC pairs and WT AdamW→Muon upper-edge at all three lengths; 36 branches in four approved 2× jobs 30881185–88. E1 second extension remains queued. E16 AdamW transfer half/center/2× bpb 0.920545/0.910525/0.906442, Muon two active and one queued. See reports/sparsity_e4_initial_finetune_grid.md.

- **Dense E1 pilot complete (2026-11-28 18:22 Eastern).** Coordinator complete at 18:11:26, 405 branches and W&B 405/405, all 24 LR winners interior, no divergence in selected analyses. 72 selected endpoint rows reproduced exact D1 selection means; F_route zero and F_fixed=F at every selected endpoint, as expected at E1. See reports/sparsity_e1_finetune_pilot_complete.md. E4 371 saved, E16 3/6 transfer.

- **E4 first FT LR extension complete (2026-11-28 19:22 Eastern).** 396/396 synced, three SC Muon-FT cells remain upper-edge, all WikiText/960-step SC selections bracketed. Two 4× jobs 30887781/82 running. E16 5/6 transfer, Muon half/center 0.899506/0.895983 bpb; 2× running. Both watchers healthy.

- **E4 pilot complete and E16 initial 3B checks complete (2026-11-28 20:22 Eastern).** E4 coordinator finished at 19:40:19, 414/414 W&B, all 24 LR selections interior and 72 selected endpoint records. E16 Muon center retained at 9.039309e-4 with val 0.895983 bpb; AdamW upper-edge 0.906442 at 2× triggers 4× job 30893396. Independent E16 runs have offline W&B records pending sync.

- **E16 final pretraining LRs selected (2026-11-28 22:22 Eastern).** AdamW 4× loss 0.916617, brackets 2× best measured 0.906442, log₂ vertex 0.001091307 selected. Final AdamW base 30903555 running. Selected Muon center 0.000903931 already complete. See reports/sparsity_e16_pretrain_lr_selected.md.

- **Nazar E16 transfer W&B histories verified (2026-11-28 22:28 Eastern).** Six unique offline transfer records replayed under original IDs in the shared E16 group after sync CLI did not expose the histories. Verified all validation metrics and final losses; both center records contain one identical duplicate cloud validation row at 8000. Existing hgo half-rate record untouched.

- **All pretraining bases complete (2026-11-28 23:31 Eastern).** E16 final AdamW 0.906924 validation / 0.895128 D0 bpb, Muon 0.895983 / 0.884656. Pinned SHA256 manifest, final cross-E plot and raw table; W&B main jtag4230 verified all 147 history steps and 24 validation records. E16 canary 30912906 running. Registry refreshed. See reports/sparsity_pretraining_complete.md.

- **E16 initial FT grid complete (2026-11-29 08:22 Eastern).** Rich-router GPU canary passed (18 distinct NPZs, 423,748,852 bytes); all 360 initial branches completed, zero divergence. Three SC pairs and WT AdamW→Muon select upper-edge LRs. Four 2× extension jobs 30946395/96/97 and 30946400 (36 branches), 19 finished, 347 prior W&B records verified and new batch syncing. See reports/sparsity_e16_initial_finetune_grid.md.

- **E16 fine-tuning pilot complete (2026-11-29 09:26 Eastern).** Coordinator 30865260 exited 0:0 at 09:22:12, 414/414 branches complete and W&B verified (digest, checkpoint steps, scalar summary), 24 interior LR choices, zero divergence, 72 selected endpoint rows verified against selection and replay decomposition. All new sparsity pilot compute complete. See reports/sparsity_e16_finetune_pilot_complete.md.

- **Cross-sparsity endpoint and router analysis (2026-11-29 12:10 Eastern).** Verified 288 selected endpoints for E=1/4/8/16 (PT seed42, FT seeds1–3, three common horizons). Prior E8 targets SC 1.50/WT 0.25 inside common support; retrospective cross-E proposal. F, threshold sensitivity, log2 fits, hard/soft router Spearman and paired mismatch contrasts, actual checkpoint sensitivity and paired D0 document replay intervals saved. SC mismatch positive at proposed targets; WT Muon-base E1/E4 reversals, weak pooled balance correlations, signed replay shares 2.7–12.0%. Independent source checks and numerical audit, targeted tests. No new training or forward eval jobs. Updated AGENTS with candid negative/null reporting rule. See reports/cross_sparsity_matched_learning_and_routing.md.

- **Long-pilot and fixed-LR replication launched (2026-11-29 12:35 Eastern).** Authorized scope E1/4/16 long pilots both corpora (seed42, FT seeds1–3, 1/4–1× anchors and edge extensions), then seeds43/44 at existing PT and selected FT LRs, including E8 WT long replication. Rich eval-only agreed. Reviewed pin 45d882a, 70 targeted tests. Hgo E1/E4 coordinators 30965956/30965957 submitted; Nazar E16 request acknowledged. Global stage-2 barrier implemented. Hourly monitoring active.

- **Long pilot canaries complete (2026-11-29 13:22 Eastern).** E1/E4 each five branches and 26 unique rich NPZs; all 10 W&B histories verified. Overly strict 5e-5 repeat-loss gate stopped coordinators. Independent identity/schedule/fingerprint checks pass, differences start at step2 pre-branch, max endpoint D0 delta 0.00534/0.01360, consistent with previous E8 GPU repeat variation. Record deltas instead of demanding bitwise equality and resume same canaries. See reports/sparsity_long_canary_repeat_check.md.

- **E16 continuation fallback (2026-11-29 14:38 Eastern).** No Nazar claim after two hours; withdrawal note M-20261129-193626-harry read and done. Prior hgo fallback allocation applies. E16 will queue at nice 1000 using shared read-only seed42 pins and hgo training/eval inputs, ten rehashed matches. Added source-root-independent provenance and cross-owner path/hash verification. E1/E4 remain under hgo active.

### 2026-11-29 — current router mechanism evidence

Harry approved saved-data document, time-course, horizon and replay tests using
existing FT seeds, including token- and expert-level diagnostics. Published
`reports/router_mechanism_evidence.md` and matching HTML with traceable figures
and tables. Audited selected and complete clean grid cohorts. Negative and
heterogeneous findings include weak held-out incremental prediction, reversal
under equal-document weighting on StarCoderData, and strongly adverse replay
at actual E8 long states despite positive replay at common matched learning.
Fixed the analyzer's dense sampled-logit position alignment and deterministic
memory-map cleanup on NFS. Existing fit runs and saved arrays are unmodified.

### 2026-11-30 — E1/E4 StarCoderData long pilots

Verified both completed seed-42 long LR grids and reported selected rates,
matched-learning and signed replay outcomes in
`reports/sparsity_long_starcoderdata_e1_e4.md`. All seed-level F(1.50)
estimates are unchanged at five horizons; E4 adverse replay extends the
long E8 counterexample. Refreshed the actual checkpoint index (4,140 run
records and 41,896 step records) while the other pilot waves run.

### 2026-11-30 — Endpoint-only cross-sparsity evidence report

Merged and audited all 576 distinct selected-LR fine-tuning endpoints, including E1/E4 long StarCoderData. Produced `reports/endpoint_tradeoff_evidence.md` and HTML, ten matched-learning 2×2 tables, log2-E fits, endpoint trade-offs and per-layer routing/replay plots. Exact seed-level minima match the original common cohorts; bootstrap, cohort nesting, endpoint identities and per-layer ranks independently reviewed. No new compute launched for this analysis.

### 2026-11-30 — Long-pilot coordinator recovery

At 20:33 Eastern, a transient Slurm controller outage terminated all three
coordinators. The GPU child ledgers and completed results remained intact.
Resubmitted the E16 coordinator as 31136120 (pin 445d626); it resumed and
submitted three needed SC LR edge groups. Initial E1/E4 restart reused
obsolete coordinator scripts, which failed the already superseded 5e-5
repeat numerical tolerance. Corrected using the actual prior Slurm
SubmitLine and reviewed 518a423 scripts: E1 31137099, E4 31137100.
No experiment parameters or GPU child IDs were changed; normal signed
repeat checks and frozen provenance remain required.

### 2026-12-01 — E4 WikiText long pilot complete

Audited 285 WikiText extension records, including W&B, selected LR brackets and source config/NPZ paths. See `reports/sparsity_long_wikitext_e4.md` for the five endpoint horizons, matched F(0.25), replay and repeated-short checks. Fixed-learning minima are unchanged; 11/12 selected runs learn less at 3,200 than at 1,920, but all 24 long replay reductions remain positive. E4 whole pilot finished with 510/510 verified records. Registry rebuild on login was terminated; queued a small read-only CPU registry job 31159754 instead.

Registry CPU job 31159754 completed successfully at 01:24 Eastern; snapshot refreshed to 4,500 run/reference and 46,032 checkpoint rows (zero lost or duplicated keys). All 510 E4 long-pilot completed records present.

### 2026-12-01 — E1 WikiText long pilot complete

Audited 285 WikiText extension records and all eight final LR selections; entire E1 pilot 540/540 W&B verified. See `reports/sparsity_long_wikitext_e1.md` for endpoints, fixed-learning F(.25), controls and replay. Dense control shows backward validation learning in three arms without routing change; Muon→AdamW improves. All matched-learning minima unchanged. E1/E4 complete and E16 unclaimed by Nazar, so its two pending edge groups restored to ordinary user nice=0. Registry refresh CPU job 31168417 queued.

Registry CPU job 31168417 completed at 04:24 Eastern; new 4,560 run/reference and 46,716 checkpoint rows retained every prior key and include all 540 E1 long-pilot completed records.

### 2026-12-01 — E16 StarCoderData long pilot complete

Audited 225 extension records and all eight long LR selections; 225/225 verified W&B. `reports/sparsity_long_starcoderdata_e16.md` documents endpoint trade-offs, F(1.50), control differences, and signed replay: all six AdamW-base 3,200-step selected states adverse and six Muon-base positive. E16 coordinator submitted 12 WikiText initial groups; restored ordinary user nice=0 after E1/E4 complete. Registry refresh CPU job 31181391 queued.

Registry CPU job 31181391 completed at 08:31 Eastern; new 4,590 run/reference and 47,058 checkpoint rows, no lost or duplicated keys; all 225 E16 SC completed long-pilot records present.

### 2026-12-01 — Updated consolidated endpoint evidence

Added 72 newly finalized E1/E4 WikiText and E16 StarCoderData selected endpoints to a new dated snapshot. `reports/endpoint_tradeoff_evidence_20261201.html` and Markdown retain the original common-support F(1.50)/F(.25) tables (all 96 individual selections identical). Regenerated endpoint-only trade-offs and protocol plots, including 648 replay endpoint rows and nested base summaries. The older Nov30 snapshot is retained unchanged. Independently verified all source identities, matched calculations, replay decomposition and output geometry. No cluster computation.

### 2026-12-02 — Final long pilot and seed replication launch

E16 WikiText 315 verified branches; all eight long-LR minima bracketed and all 12 matched F(.25) minima unchanged. See `reports/sparsity_long_wikitext_e16.md`. Global long-pilot barrier complete: E1 540, E4 510, E16 540, 1,590 W&B-verified. Verified fresh storage quotas (300.6 GB scratch, 847.8 GB pool), no conflicting claims/replica paths, and exact frozen input symlinks. Pinned reviewed storage fallback 19e70f1; submitted E1/E4/E8/E16 CPU replication coordinators 31335949/50/55/57 with scratch E1/E8, pool-direct E4/E16. No new LR sweeps. Registry CPU refresh 31335977 submitted.

Registry CPU job 31335977 completed at 09:27 Eastern; new 4,907 run/reference and 50,651 checkpoint rows, no lost or duplicated keys. All 540 E16 long-pilot completed records present.

### 2026-12-02 — Complete five-horizon pilot endpoint report

Finalized 672 selected endpoints (480 seed42 and 192 E8 other bases) with balanced five-horizon comparisons across E and both corpora. `reports/endpoint_tradeoff_evidence_20261202.html` and Markdown include all new E16 WikiText endpoints and exact unchanged primary F minima, matched layer/replay tables and updated trade-offs. 26 targeted tests and independent audits passed; older snapshots retained. No new compute for reporting.

### 2026-12-02 — Dense-control pretraining replication complete

All four new E1 bases complete at 11,445 steps. Verified actual final model/meta/source config and W&B exact 24 evaluation-history points per new run; pinned 6-base manifest preserved, original transfer alias unmodified. `reports/sparsity_pretraining_replication_e1.md` records paired validation and D0 gains. E1 first SC FT wave queued; registry CPU job 31354722 submitted.

Registry CPU job 31354722 completed at 12:26 Eastern; 4,911 run/reference and 50,683 checkpoint rows, no lost or duplicated keys; four E1 replicated pretraining sources and 32 model checkpoint rows added.

### 2026-12-03 — All pretrained-seed replicas complete

After SSH restoration, verified all 12 new bases source result, actual pinned final checkpoints and exact W&B 24-point validation/D0 histories. E4/E16 each have 6/6 bases. Reports `reports/sparsity_pretraining_replication_e4.md` and `reports/sparsity_pretraining_replication_e16.md` capture exact manifests, preserved E16 Nazar anchors, pool-direct new sources and paired seed means. All 24 study bases available. FT replication 96/768 saved, 90 verified. Registry refresh CPU 31432312 submitted.

Consolidated all 24 verified base records in `reports/cross_sparsity_pretraining_replication.md` with numerical means/SD, paired gaps, parameter counts, LRs, figure and all 576 eval history rows. Original E8 metadata/paths and historical logging scope audited, new base histories verified separately.

Registry CPU job 31432312 completed at 00:26 Eastern; 5,023 run/reference and 51,931 checkpoint rows, no lost or duplicated keys. All eight additional E4/E16 pretraining replicas/64 model-weight checkpoints and 99 completed selected FT replicas included.

**2026-12-03, E8 FT replication:** Coordinator 31335955 and final GPU job 31395022 completed 0:0 at 07:40. All 48 new endpoints passed online W&B history/source-digest checks and both fixed-LR coordinator data audits. New `scripts/replicated_endpoint_evidence.py` validates frozen 672-record prior, exact seed42 LR reuse, source pins, online verification digests, and only reports complete 180-endpoint dataset×E cohorts; 15 tests pass including previous endpoint regressions and independent review. [E8 milestone](reports/sparsity_finetuning_replication_e8.md), raw sources and analysis saved. WikiText 36/36 individual matched minima unchanged, 36/36 learn less at 3200 vs 1920. Registry CPU 31463862 snapshot at 08:04:58, 5,109 runs/52,916 steps, no lost or duplicate keys, 181 completed replication branches.

**2026-12-03 E1 StarCoderData replication:** 120/120 new branches W&B and all five coordinator fixed-LR audits passed, no divergence; E1 moved to WikiText s43. Dense mismatch persists across all three base means; report `reports/sparsity_finetuning_replication_e1_starcoderdata.md` and HTML with 2×2, raw endpoint data, comparable E8 figure. SSH restored by Harry 13:50 after 10:51 loss. E16 coordinator preempted twice but auto-requeued under same ID without losing child records. Registry CPU 31496446 completed, 14:01:13 snapshot: 5,247 runs/54,445 steps, 314 completed new FT branches and no lost/duplicate keys.

**2026-12-03 E4 StarCoderData replication:** all 120 new branches W&B and five fixed-LR coordinator audits passed, no divergence, moved to WT seed43. Report `reports/sparsity_finetuning_replication_e4_starcoderdata.md` with replicated E1/E4/E8 curves, matched F tables and raw endpoint data. Muon-pretrained descriptive gap nonmonotone E1→4→8. Registry CPU 31515426 completed at 16:28:01, 5,297 runs/55,001 steps, 363 new FT branches, no lost/duplicate keys.

**2026-12-03 E16 StarCoderData replication:** 120/120 new E16 branches W&B and all five fixed-LR paired-data audits verified; all 720 StarCoderData endpoints replicated. Four-sparsity [report](reports/sparsity_finetuning_replication_e16_starcoderdata.md), raw tables and figures. E16 Muon-pretrained mismatch gap .0996, comparable to E1, nonmonotone. Registry job 31551553 snapshot 22:08:15, 5,390 runs/56,030 steps, 453 new replicas, no lost or duplicate keys.

**E16 WikiText seed44 handoff:** Harry approved sending the untouched 60-branch wave to Nazar. Reviewed code b5f2654 (40 tests, independent review) freezes external owner, requires absence of local ledger/output, verifies all 60 external records then analyzes both roots. Canceled only old CPU coordinator 31335957, kept all 13 seed43 GPU job IDs. Nazar submitted 13 jobs (receipt M-20261204-030902-nazar); his actual nested output was reconciled by canceling pending CPU 31553088 and correcting marker/script prior to launching 31553346. Training pin 19e70f1 unchanged. No GPU job canceled or duplicated. Registry alias requested, monitor includes external root and stable W&B identities.

**2026-12-04 Nazar E16 WikiText s44 handoff complete:** all 13 GPU jobs completed 0:0 and all 60 result identities/data hashes/paired training fingerprints/rich capture verified. Missing W&B tracking repaired with stable-ID backfill CPU jobs 31566758,31572337,31577504,31581169,31587083,31591678; first immediate verification failed due ingestion lag, later exact audit passed, all 60 verified. Registry job 31591679 snapshot 05:32:24 has 5,550 runs/57,800 steps, all 60 actual nested Nazar paths (reviewed inventory 4c88dfc), no lost/duplicate keys. [Report](reports/sparsity_finetuning_replication_e16_wikitext_nazar.md). HGO E16 seed43 still required for full cohort.

**2026-12-04 E16 full replication:** coordinator31553346 COMPLETED0:0 at07:52:51; all 120 new WT endpoints passed joint fixed-LR data audits and exact W&B/source checks. E16 360 selected endpoints both datasets. [Report](reports/sparsity_finetuning_replication_e16_wikitext.md) E8/E16 WT F tables and curves; all36 E16 endpoints decline learning from1920 to3200. Registry CPU31607410 snapshot08:26:49, 5,613 records,58,512 steps, 669 new FT branches, no lost/duplicates.

### 2026-12-04 16:08 Eastern — complete replicated training grid and mechanism launch

- Last two WikiText seed44 GPU groups 31559485/31627930 and CPU coordinators
  31617118/31627935 completed 0:0 at ~15:50. Recovered E4 node thread-resource
  failure with exact unchanged script and excluded failed node; no finalized
  result from failed attempt mixed with valid evidence. No divergence.
- Exact online W&B audit: all 1,590 new pilot branches and 768 new replica
  branches verified. Registry job 31660704 completed 0:0, 5,719 run / 59,667
  checkpoint keys, zero lost/duplicate; both authors' actual paths retained.
- [Complete endpoint comparison](reports/replicated_endpoint_evidence.md):
  1,440 selected endpoints, 160 summaries, 288 per-seed minima, 32 F cells,
  144 paired contrasts, all eight complete cohorts. Independent reviewer
  recomputed all summaries/minima/contrasts and 43 source hashes without
  discrepancy. Common support [1.4136,1.7039] SC and [.1728,.3679] WT.
  SC mismatch positive in all 24 paired base means; WT E4 Muon-base reversal
  persists (−.0112), WT E1 Muon near-zero (+.0039). All 144 SC learning
  endpoints rise 1920→3200, 132/144 WT decline.
- Approved full saved-data router analysis launched under reviewed c165774,
  manifest counts 1,440 selected / 2,559 LR grid / 288 matched minima, all
  upload hashes checked. Remote root `/home/hgo/jobs/router-mechanism-replicated-20261204`.
  Jobs 31663448 meta, 31663452 docs, 31663455 grid, 31663456 token/expert array,
  31663458 merge, 31663459 model, 31663460 document statistics, 31663461 joint
  threshold bootstrap, 31663462 intervals. CPU only; no new model training.
  Hourly monitor remains active through final mechanism output verification.

- 2026-12-04 17:50: complete metadata/documents/grid extraction (16,416 refs,
  12,203 physical states), threshold 10,000-draw job completed 0:0. Independent
  within-run F audit verified 1,404 minima, 702 paired differences; E1 WT60
  unsupported at .12. [Milestone](reports/replicated_within_run_and_replay.md)
  documents reversals and negative replay on replicated E8 SC M→A and E16 WT
  A→A. Remaining token/expert shards and dependent jobs monitored.

- 2026-12-04 18:52: all 8 route shards and merge completed 0:0, 12,203
  physical states. Local per-layer and token/expert reductions reviewed, 10
  tests passed and independent actual-data recomputation agreed. [Report](reports/replicated_router_token_expert.md)
  gives 12,960 sparse-layer minima, 1,680 layer correlations, 1,440 D0 and
  1,128 D1 exact endpoint hard-route captures. Three statistical successors
  remain queued; no extra training.

- 2026-12-04 19:16: ORCD ControlMaster socket disappeared; user alerted
  immediately, no new auth attempted. Last verified 13/16 analysis tasks;
  three statistical successors eligible. Ran unchanged c165774 model and
  interval scripts locally on exact extracted CSVs; 21 model tables, full
  minimum-F verification and 32,832 branch/interval/split references. [Milestone](reports/replicated_router_model_evidence.md)
  includes full model-level evidence; document stats and remote accounting
  remain pending. Hourly timer and watcher continue.

- 2026-12-05 17:38 Eastern: authenticated SSH master restored. Remote model
  and interval jobs completed 0:0; 27 CSV/gzip outputs matched local copies
  byte-for-byte or to floating-point precision (maximum coefficient absolute
  difference <1e-13; seven regression tables differed only numerically,
  condition number difference <4e-12). Document-statistics job 31663460
  failed preflight `cmp`: all 16,416 manifest rows differ only in the
  node-local checkpoint_device (st_dev), with inode, path, state IDs, all
  scientific fields and ordering identical. Replace byte comparison with
  strict field comparison allowing only decimal device differences. 12
  targeted tests and independent review passed. Retry only original
  document-statistics analysis, preserving input archives and code pin.

- 2026-12-05 18:20 Eastern: SSH restored; retry 31816309 completed 0:0
  (6m07s) and all sixteen planned scientific analysis tasks now accounted
  for. Five final document CSVs transferred and SHA verified; 294,464
  association rows, 92,020 bins, 12,672 FE results, 288 permutation rows,
  8,208 trajectory rows. Coverage/decomposition and replay scalar checks
  passed. [Full document milestone](reports/replicated_document_inference.md)
  and [final consolidated report](reports/replicated_router_mechanism_evidence.md).
  Long SC adverse replay in 23/36 sparse base-cells at 3,200, WT only2/36;
  document displacement–forgetting associations strongly weighting dependent.
  All training and analysis complete; no remaining scientific compute.

- 2026-12-06: standardized all five Section 1 line figures in the final joint
  report. Blue for AdamW pretraining, orange for Muon pretraining, solid for
  matched and dashed for mismatched fine-tuning. Added a reproducible plot
  entry point and two passing style/panel tests. All data, mean/SD estimates
  and unsupported-horizon status retained.

- 2026-12-06: centralized optimizer-pair plot styling in
  `scripts/plot_styles.py` and carried it through report generators for
  endpoint/LR/validation trajectories, model/router time courses and replay
  endpoints. Marker shape identifies horizons or E in fixed-pair panels,
  and open markers identify incomplete historical replication or horizon
  coverage as labeled. Regenerated available affected line figures from
  saved tables and added formal B, adjacent A, and marginal TV definitions
  to the replicated model report. All 70 selected tests passed and independent
  review verified the style semantics and scoring formulas. No scientific
  result tables changed.

- 2026-12-06: added four matched-step endpoint figures to Section 1 of the
  consolidated report (learning and forgetting separately for SC and WT,
  E=1/4/8/16 panels, all five horizons and four optimizer pairs). Means and
  SDs retain the three-pretrained-base estimand. Muon FT learns more in
  40/40 SC and 36/40 WT cells; same-step forgetting is less consistent.
  All 320 plotted means and error bars checked against the raw 1,440
  endpoints; 14 targeted tests passed. Regenerated Markdown/HTML report
  figures in PNG and PDF without changing scientific outputs or running
  new experiments.

- 2026-12-06: Harry approved the Q2/Q3 diagnostic presentation and added
  the standing instruction to recommend scientifically better plots/analyses
  with their rationale. The full joint evidence report now contains eight
  horizon-diagnostic figures (both adjacency normalizations in one figure per
  corpus), a direct paired matched-learning contrast figure, and two signed
  χ₁ scatter plots. Joined 1,440 audited final states and all 16,416 D₀
  interval references from saved inputs; verified 288 existing minimum-F
  brackets. Unnormalized adjacency rises in 36/36 sparse matched-learning
  base-pairs, but time-normalized adjacency rises in only 22/36. The SC
  Muon-base mean switch effect on χ₁ is −5.55 pp (8/9 pairs positive, one
  severe outlier); WT Muon-base +3.67 pp (9/9 positive). Added exact source
  tables under `results/router_mechanism/replicated/horizon-diagnostics/`
  with checksums and reproducible figures. All 1,440 endpoint scalar values
  agree with independent raw-route reductions (maximum absolute difference
  4.45e−16); 29 targeted tests passed. Independent subagent audit recomputed
  the entire endpoint/interval join, 288 matched minima, 576 base means,
  paired contrasts, normalization counts and signed replay shares without
  discrepancy. No new cluster compute.

- 2026-12-06: removed the dense-control panels from the eight Q2 horizon
  figures (sparse E=4/8/16 only; Q1/Q3 and raw tables unchanged). The main
  HTML report now auto-generates numbered captions below all 25 figures,
  including the consecutive within-run images. Eight targeted tests passed.

- 2026-12-06: the consolidated report (Section 2) now lists the exact
  checkpoint steps and adjacent-instability interval lengths for every run
  length, next to the two adjacent-instability figures. Read from the saved
  D₀ interval export; all 144 runs per dataset and length share one schedule.
  Documentation only; no figures, results or analysis code changed.

- 2026-12-06: at Harry's request, added a version of the matched-learning
  router–forgetting correlation table with the three pretraining seeds pooled
  (36 points for F, 18 for ΔF per dataset) and a scatter figure of the
  displacement and MaxVio points. New `scripts/pooled_router_forgetting.py`
  first reproduces all 40 published per-seed correlations from the saved
  per-run values (5 tests passed). Pooled and per-seed values differ by at
  most .10. The original table is unchanged; no cluster compute.

- 2026-12-06: at Harry's request, Section 3 of the joint report now also shows
  route replay at fixed run length (χ₁ figures for both datasets, a summary
  table, and linked R figures) and states the replicates, the D₀ tokens used
  and that replay was never run on D₁. New `scripts/plot_replay_by_steps.py`
  uses the saved endpoint base means; its R and F match the independent
  per-document replay analysis for all 360 sparse cells (4 tests passed).
  Matched-learning figures unchanged; no new forward passes or cluster compute.

- 2026-12-06: added a paper-sized replay summary (`scripts/plot_replay_compact.py`)
  combining the fixed-run-length χ₁ results by optimizer pair with the
  helps/harms counts. Same saved data as the full figures (3 tests passed).

- 2026-12-06: added print-size paper figures and LaTeX tables under
  `reports/paper-figures/` (`scripts/paper_figures.py`): trade-off curves,
  forgetting table and mismatch gap (Q1), router effects and a three-row
  correlation table (Q2), and the compact replay figure (Q3). Harry agreed to
  report only displacement, MaxVio and load TV for Q2. All table entries were
  checked against the per-run matched minima (5 tests). Captions are left to
  the authors. No new analysis or cluster compute.

- 2026-12-06: revised the paper figures at Harry's request. The trade-off
  figure uses a log forgetting axis and omits WikiText runs beyond one epoch
  (1,920 and 3,200 steps); an appendix version keeps them. The forgetting table
  now bolds the better fine-tuning optimizer per block row, and the correlation
  table separates rho(m, F) from rho(delta m, delta F). No matched WikiText
  value depends on the omitted runs (tested). 10 tests passed.

- 2026-12-06: the paper trade-off figures are back on linear axes, with one
  marker size and no run-length legend (Harry's choice). Data unchanged.

- 2026-12-06: added `reports/claim_statistics.md` at Harry's request: pooled
  sign tests for the mismatch gap (SC 24/24, WT 21/24 bases) and router metrics,
  permutation p-values for the router correlations, percentage gaps, the
  run-length explanation for per-step instability, and an absolute-loss
  comparison of optimizer pairs. New `scripts/claim_statistics.py` (6 tests)
  writes `results/claim_statistics/`. Exploratory, saved data only.

- 2026-12-06: added the expert weight-change study (`scripts/expert_weight_change.py`,
  11 tests, `reports/expert_weight_change.md`). All experts of a layer change by nearly the
  same amount (SD/mean 3-8%), so the draft's justification of replay does not hold. The
  mean change does not consistently predict the replay benefit. The per-expert endpoint
  table is now committed (2.5 MB) and matches the trainer's logged mean and spread.
- 2026-12-06: added the dependence of the mismatch gap on the learning target, with sign-test
  p-values, to `scripts/claim_statistics.py` and `reports/claim_statistics.md`, plus a paper
  figure and table. SC falls from 24/24 bases at 1.50 to 15/24 at 1.70 (p = 0.31); WT rises
  from 18/24 at 0.175 to 24/24 at 0.32.

- 2026-12-06: added a print-size replay-by-sparsity figure
  (`reports/paper-figures/appendix_replay_by_sparsity`) for the paper's appendix. At Harry's
  request, the Methodology and Results of `report.tex` in the separate paper repository
  (`nlp-optimizers-gh`) were edited to match the experiments as run, using these figures.

- 2026-12-07: added three paper figures approved by Harry: the headline figure of forgetting at
  matched learning by sparsity (`q1_forgetting_by_sparsity`), learning against run length
  (`appendix_learning_by_steps`) and expert weight change at every endpoint
  (`appendix_expert_change`). The expert study's summaries gain the least- and most-changed
  expert per layer. Same saved data; no results changed.

- 2026-12-08: at Harry's request, the replay outcome whose 95% interval includes zero is now
  labelled "insignificant" instead of "unclear" in `scripts/plot_replay_compact.py`, its figures
  (`reports/paper-figures/q3_replay`, `replay-by-steps/replay_compact`) and their captions.
  Label only; the classification and all counts are unchanged.
