# StarCoderData long-horizon pilot — E=1 and E=4

**2026-11-30.** The completed seed-42 extensions now establish the long-horizon
learning/forgetting frontier for the dense control and E=4. All eight
optimizer/architecture curves continue to learn as the budget grows, but
forgetting depends strongly on the D1-selected LR. At the existing matched
learning target \(\ell_0=1.50\), the original result is unchanged. All 12
selected E=4 runs at 3,200 steps have negative hard-route replay reduction.

## Scope and verification

Each architecture has two pinned 3B-token pretrained bases (seed 42,
step 11,445), four optimizer pairs and three paired FT seeds (1–3).
Horizon-specific LRs minimize mean final D1 loss. The initial extension
grid tests ¼×, ½× and 1× the original 960-step winning LR, adding factor-two
boundary values as needed. Every run has its own final
20% LR decay following an eight-step warmup. At 65,536 tokens per step, the
1,920- and 3,200-step budgets process 125,829,120 and 209,715,200 tokens.

| E | Initial branches | Extra edge branches | Total verified | Runs per long horizon |
|---:|---:|---:|---:|---:|
| 1 | 180 | 75 (five LR cells) | 255 | 51 |
| 4 | 180 | 45 (three LR cells) | 225 | 45 |

Each LR cell saves all five branch endpoints (60, 240, 960, 1,920, 3,200)
for three FT seeds, including short controls. The current report includes
only StarCoderData. WikiText-103 extension and pretraining-seed replication
remain separate stages.

The coordinator analyses for both long horizons have status
`grid_brackets_optima`. I independently verified all 480 branch result/config
pairs, the existence of each endpoint evaluation NPZ, the 24 original
960-step winning run records, and every selected LR against the three
constituent runs' D1 losses. All 16 long LR choices have tested neighbors
on both sides, three completed finite runs and matching pretrained model
hashes. Training file identities, D0/D1 evaluation hashes and all 15
horizon-by-FT-seed batch fingerprints agree across optimizer arms, LRs and
both architectures. The lead agent verified all 480 W&B branch histories.
This audit uses saved result scalars and verifies evaluation-file existence;
it does not repeat forward passes or independently reduce their NPZ arrays.

[Per-run sweep and source paths](../results/sparsity_long_starcoderdata_e1_e4/sweep_endpoints.csv) ·
[Analysis JSON hashes and provenance](../results/sparsity_long_starcoderdata_e1_e4/provenance.json).

## Selected endpoints

Values are mean ± sample SD over three FT seeds conditional on the single
pretrained base for each setting. L and F are learning and forgetting in
nats/token. R is signed replay reduction (natural minus replay D0 loss).

| E | Pre → FT | Steps | Selected LR | L | F | R |
|---:|---|---:|---:|---:|---:|---:|
| 1 | AdamW → AdamW | 960 | 0.001686938 | 1.7152 ± 0.0025 | 1.2525 ± 0.0173 | 0.0000 ± 0.0000 |
| 1 | AdamW → AdamW | 1,920 | 0.001686938 | 1.7863 ± 0.0018 | 1.4373 ± 0.0063 | 0.0000 ± 0.0000 |
| 1 | AdamW → AdamW | 3,200 | 0.001686938 | 1.8325 ± 0.0005 | 1.5246 ± 0.0094 | 0.0000 ± 0.0000 |
| 1 | AdamW → Muon | 960 | 0.001771551 | 1.7398 ± 0.0013 | 1.2725 ± 0.0081 | 0.0000 ± 0.0000 |
| 1 | AdamW → Muon | 1,920 | 0.001771551 | 1.8095 ± 0.0012 | 1.4343 ± 0.0050 | 0.0000 ± 0.0000 |
| 1 | AdamW → Muon | 3,200 | 0.001771551 | 1.8545 ± 0.0006 | 1.5235 ± 0.0085 | 0.0000 ± 0.0000 |
| 1 | Muon → AdamW | 960 | 0.0008434689 | 1.6048 ± 0.0008 | 0.9829 ± 0.0174 | 0.0000 ± 0.0000 |
| 1 | Muon → AdamW | 1,920 | 0.001686938 | 1.6863 ± 0.0022 | 1.6828 ± 0.0024 | 0.0000 ± 0.0000 |
| 1 | Muon → AdamW | 3,200 | 0.001686938 | 1.7411 ± 0.0004 | 1.6866 ± 0.0022 | 0.0000 ± 0.0000 |
| 1 | Muon → Muon | 960 | 0.001771551 | 1.6746 ± 0.0011 | 1.2535 ± 0.0148 | 0.0000 ± 0.0000 |
| 1 | Muon → Muon | 1,920 | 0.001771551 | 1.7384 ± 0.0008 | 1.4246 ± 0.0046 | 0.0000 ± 0.0000 |
| 1 | Muon → Muon | 3,200 | 0.0008857757 | 1.7825 ± 0.0005 | 1.0911 ± 0.0074 | 0.0000 ± 0.0000 |
| 4 | AdamW → AdamW | 960 | 0.001280261 | 1.6881 ± 0.0016 | 1.1358 ± 0.0131 | 0.0362 ± 0.0023 |
| 4 | AdamW → AdamW | 1,920 | 0.0006401304 | 1.7620 ± 0.0002 | 0.8615 ± 0.0012 | 0.0295 ± 0.0030 |
| 4 | AdamW → AdamW | 3,200 | 0.0006401304 | 1.8124 ± 0.0005 | 0.9999 ± 0.0082 | -0.0368 ± 0.0059 |
| 4 | AdamW → Muon | 960 | 0.0008793402 | 1.7109 ± 0.0010 | 0.7982 ± 0.0086 | 0.0432 ± 0.0012 |
| 4 | AdamW → Muon | 1,920 | 0.0008793402 | 1.7868 ± 0.0006 | 0.9768 ± 0.0024 | 0.0378 ± 0.0040 |
| 4 | AdamW → Muon | 3,200 | 0.0008793402 | 1.8360 ± 0.0003 | 1.1378 ± 0.0076 | -0.0826 ± 0.0095 |
| 4 | Muon → AdamW | 960 | 0.0006401304 | 1.5997 ± 0.0004 | 1.1550 ± 0.0154 | 0.1297 ± 0.0016 |
| 4 | Muon → AdamW | 1,920 | 0.0006401304 | 1.6798 ± 0.0005 | 1.2817 ± 0.0042 | 0.0990 ± 0.0172 |
| 4 | Muon → AdamW | 3,200 | 0.0006401304 | 1.7328 ± 0.0003 | 1.4003 ± 0.0060 | -0.3561 ± 0.1447 |
| 4 | Muon → Muon | 960 | 0.0008793402 | 1.6676 ± 0.0005 | 1.0800 ± 0.0182 | 0.0507 ± 0.0018 |
| 4 | Muon → Muon | 1,920 | 0.0008793402 | 1.7390 ± 0.0010 | 1.2539 ± 0.0120 | -0.0138 ± 0.0171 |
| 4 | Muon → Muon | 3,200 | 0.0008793402 | 1.7821 ± 0.0008 | 1.5231 ± 0.1410 | -0.7758 ± 0.3289 |

[All five horizons: mean and SD](../results/sparsity_long_starcoderdata_e1_e4/selected_endpoint_means.csv) ·
[Selected endpoint values for each FT seed](../results/sparsity_long_starcoderdata_e1_e4/selected_endpoints.csv).

![Learning–forgetting frontiers and signed replay reductions](../results/sparsity_long_starcoderdata_e1_e4/selected_endpoint_curves.png)

## Changes with horizon and LR

All eight selected-LR endpoint curves move forward in learning from 960 to
1,920 to 3,200 steps. This is also true for every individual FT seed. The
earlier WikiText concern about backward movement along the learning axis does
not appear in these cohorts. Two curves move downward in forgetting as
learning increases, and one exhibits a large upward jump. All three are
associated with changing the D1-optimal LR.

| Setting | Long LR relative to original 960 optimum | Change at selected LR | Same budget at the original LR |
|---|---|---|---|
| E1 Muon → AdamW | 2× at 1,920 and 3,200 | At 1,920, L increases from 1.6048 to 1.6863 and F jumps from .9829 to 1.6828 | 1,920 with the old LR gives L=1.6717, F=1.1665 |
| E1 Muon → Muon | ½× at 3,200 | F falls from 1.4246 to 1.0911 while L increases from 1.7384 to 1.7825 | 3,200 with the old LR gives L=1.7749, F=1.5619 |
| E4 AdamW → AdamW | ½× at 1,920 and 3,200 | F falls from 1.1358 to .8615 at 1,920 while L increases from 1.6881 to 1.7620 | 1,920 with the old LR gives L=1.7604, F=1.3261 |

The remaining five pairs retain the original LR at both long horizons. At
the same old anchor LR every curve has increasing mean L and F over the
repeated 960, 1,920 and 3,200 branches. Consequently the apparent
improvements in the forgetting trade-off under LR selection should be
attributed to the selected LR policy and horizon together. The E4
AdamW-matched case is particularly informative: a reduction of only .0016
nats/token in D1 loss at 1,920 brings .4646 less D0 forgetting.

[Same-LR controls at each long horizon](../results/sparsity_long_starcoderdata_e1_e4/anchor_lr_comparison.csv).

## Endpoint F(1.50) and same-budget mismatch

Using the paper's definition of restricted minimum forgetting, the existing
target 1.50 lies in the joint per-seed support of the original three and
extended five curves. Across E1/E4, extending the available endpoints
raises the joint upper learning bound to 1.7325 (from 1.5993); the lower
bound remains 1.3234. I selected the minimum among eligible endpoints and
crossings of adjacent horizon segments, with no extrapolation. The
minimizing endpoint or interpolated bracket and its weights are unchanged
for **all 24 seed-level curves**. The new longer runs have greater forgetting
than the existing minima at this target. The complete headline table is
therefore the same with three or five horizons.

| E | AdamW → AdamW | AdamW → Muon | Muon → AdamW | Muon → Muon |
|---:|---:|---:|---:|---:|
| 1 | 0.6890 ± 0.0120 | 0.7915 ± 0.0119 | 0.9246 ± 0.0104 | 0.8614 ± 0.0048 |
| 4 | 0.6433 ± 0.0041 | 0.7885 ± 0.0065 | 0.9986 ± 0.0147 | 0.6788 ± 0.0060 |

[Per-seed minimizing brackets and the signed replay/fixed-route decomposition](../results/sparsity_long_starcoderdata_e1_e4/matched_F_at_1p50.csv).

At a fixed training budget the question differs, since the switched and
matched arms can achieve different learning. The following signed paired
effects are switched minus matched; positive ΔF indicates more forgetting.

| E | Pretraining optimizer | Horizon | ΔL | ΔF | ΔR |
|---:|---|---:|---:|---:|---:|
| 1 | AdamW | 960 | +0.0246 | +0.0200 | +0.0000 |
| 1 | AdamW | 1,920 | +0.0232 | -0.0031 | +0.0000 |
| 1 | AdamW | 3,200 | +0.0220 | -0.0011 | +0.0000 |
| 1 | Muon | 960 | -0.0698 | -0.2707 | +0.0000 |
| 1 | Muon | 1,920 | -0.0522 | +0.2582 | +0.0000 |
| 1 | Muon | 3,200 | -0.0413 | +0.5954 | +0.0000 |
| 4 | AdamW | 960 | +0.0228 | -0.3376 | +0.0070 |
| 4 | AdamW | 1,920 | +0.0248 | +0.1152 | +0.0083 |
| 4 | AdamW | 3,200 | +0.0236 | +0.1379 | -0.0458 |
| 4 | Muon | 960 | -0.0679 | +0.0750 | +0.0790 |
| 4 | Muon | 1,920 | -0.0592 | +0.0278 | +0.1128 |
| 4 | Muon | 3,200 | -0.0494 | -0.1228 | +0.4198 |

Positive mismatch penalties at fixed learning coexist with sign reversals
at fixed budget. In E4, switching an AdamW base substantially reduces F
at 960 but increases it at the two long horizons. Switching a Muon base
increases F at 960, but at 3,200 it reduces F in all three paired FT
seeds while also reducing learning. For E1, the Muon-base same-budget
effect reverses in the opposite direction. These comparisons include the
horizon-specific selected LR policies.

[Raw paired FT-seed changes](../results/sparsity_long_starcoderdata_e1_e4/paired_optimizer_switches.csv).

## Replay deterioration at long horizons

The dense control has structural R=0. All four E4 optimizer pairs have
positive mean R at 960; Muon→Muon already has mean R below zero at
1,920. At 3,200, **all 12 individual E4 selected-LR runs have R<0**.
Restoring the old hard expert assignments now increases D0 loss. The
effect is strongest in the Muon-base runs (mean R=−.3561 for AdamW FT
and −.7758 for Muon FT), with appreciable FT-seed variability. Every E4
3,200 run has a positive reverse-order loss contrast, measuring the loss
increase when current routing is imposed on the base weights. The signed effect of
swapping assignments thus depends strongly on which weights and
their current gate probabilities are used.

This repeats the adverse long-horizon replay phenomenon observed in
[E8 StarCoderData](router_mechanism_evidence.md). It also makes a positive
switch-minus-match ΔR at 3,200 ambiguous as a mechanistic explanation:
for the Muon base, switching decreases the loss deterioration from
replaying old routes, since the matched model's R is even more negative.
The replay contrast is conditional on the actual evaluated model and
does not identify a unique causal fraction of forgetting attributed to
routing. The rich token-level arrays for these long pilot runs exist at
the recorded checkpoint NPZ paths; their new longitudinal routing
statistics have not been computed in this milestone.

## Repeated short controls

For each E, the coordinator verified all 36 same-LR original short
controls against the new repeated short branches, including complete
scientific configuration, data stream and checkpoint identities.
Non-bitwise numerical differences are retained independently rather than
pooled as additional FT seeds. Maximum absolute differences at each
horizon (new minus original, nats/token) are:

| E | Horizon | Max abs ΔL | Max abs ΔF | Max abs ΔR |
|---:|---:|---:|---:|---:|
| 1 | 60 | 0.049533 | 0.033081 | 0.000000 |
| 1 | 240 | 0.004151 | 0.010336 | 0.000000 |
| 1 | 960 | 0.001212 | 0.004661 | 0.000000 |
| 4 | 60 | 0.027976 | 0.023564 | 0.003607 |
| 4 | 240 | 0.002516 | 0.023494 | 0.013230 |
| 4 | 960 | 0.001044 | 0.011558 | 0.010618 |

The 960-step repeat differences are considerably smaller than the large
LR-associated changes in forgetting highlighted above. Original short endpoint runs remain the
authoritative points in the five-horizon curves.

[All 72 repeated-control differences](../results/sparsity_long_starcoderdata_e1_e4/short_control_differences.csv).

The long-horizon pilot establishes the selected-LR conditional endpoint
results for these two architectures. It does not extend inference across
pretrained initializations: three FT seeds are nested within base 42.
The approved replication remains necessary for that question.
