# StarCoderData long-horizon pilot — E=16

**2026-12-01.** E16's seed-42 StarCoderData extension concluded at about
08:22 Eastern. All 225 extension branches have verified W&B histories.
All four optimizer-pair endpoint curves continue learning
through 3,200 steps. The AdamW→AdamW D1-optimal LR falls to half the
original rate, improving both learning and forgetting relative to the
original 960-step point. The existing fixed-learning result at
\(\ell_0=1.50\) is unchanged. The replay reduction at 3,200 steps is
negative for every AdamW-pretrained selected state and positive for
every Muon-pretrained state.

## Scope and verification

The two pinned 3B-token E16 pretrained bases (AdamW and Muon, seed 42,
step 11,445) are each fine-tuned with both optimizers and three paired
FT seeds (1–3). LR trials branch independently at 60, 240, 960, 1,920
and 3,200 steps with final 20% linear decay after an eight-step warmup.
The 1,920- and 3,200-step horizons process 125,829,120 and 209,715,200
tokens respectively.

| Initial branches | Boundary-extension branches | Total verified | Runs per long horizon |
|---:|---:|---:|---:|
| 180 | 45 (three LR cells) | 225 | 45 |

The initial LR grid tests ¼×, ½× and 1× the original 960-step winning
rate within each optimizer pair. The two long-horizon analyses both
report `grid_brackets_optima`. Every one of the eight selected LR
cells has tested neighbors on both sides and three completed finite
seeds, with the chosen rate minimizing mean final D1 loss among tested
rates.

The original pilot was performed on Nazar's account; the extension is
on Harry's account and preserves the original pretrained model hashes.
The independent source audit checked all 225 extension result/config
pairs and all twelve original 960-step winning records, including their
Nazar source paths. The source records agree on pinned base hashes,
data identities, checkpoint schedules and endpoint NPZ existence.
D0/D1 evaluation hashes and packing, StarCoderData training-file hashes,
and all fifteen horizon-by-FT-seed data fingerprints agree across arms
and rates. The lead agent independently verified all 225 StarCoderData
W&B records against saved result digests, steps and summaries. This
source audit uses saved evaluation scalars and does not repeat inference
or reduce the endpoint NPZs.

[Per-run sweep and artifact paths](../results/sparsity_long_starcoderdata_e16/sweep_endpoints.csv) ·
[Source paths and analysis hashes](../results/sparsity_long_starcoderdata_e16/provenance.json).

## Selected endpoints

L and F are learning and forgetting in nats/token; R is signed replay
reduction (natural minus replay D0 loss). Values are mean ± sample SD
over three FT seeds conditional on the selected pretrained base.

| Pre → FT | Steps | Selected LR | L | F | R |
|---|---:|---:|---:|---:|---:|
| AdamW → AdamW | 960 | 0.0010913073 | 1.7261 ± 0.0008 | 1.1291 ± 0.0143 | 0.0609 ± 0.0039 |
| AdamW → AdamW | 1,920 | 0.00054565367 | 1.7968 ± 0.0021 | 0.8178 ± 0.0066 | 0.0033 ± 0.0119 |
| AdamW → AdamW | 3,200 | 0.00054565367 | 1.8455 ± 0.0006 | 0.9416 ± 0.0081 | -0.0227 ± 0.0134 |
| AdamW → Muon | 960 | 0.00090393085 | 1.7569 ± 0.0011 | 0.8694 ± 0.0127 | 0.0314 ± 0.0232 |
| AdamW → Muon | 1,920 | 0.00090393085 | 1.8301 ± 0.0022 | 1.0526 ± 0.0071 | 0.0226 ± 0.0249 |
| AdamW → Muon | 3,200 | 0.00090393085 | 1.8781 ± 0.0003 | 1.2017 ± 0.0018 | -0.0340 ± 0.0181 |
| Muon → AdamW | 960 | 0.00054565367 | 1.6623 ± 0.0003 | 1.0180 ± 0.0138 | 0.0964 ± 0.0038 |
| Muon → AdamW | 1,920 | 0.00054565367 | 1.7421 ± 0.0008 | 1.1482 ± 0.0057 | 0.0985 ± 0.0048 |
| Muon → AdamW | 3,200 | 0.00054565367 | 1.7947 ± 0.0002 | 1.2924 ± 0.0139 | 0.0789 ± 0.0099 |
| Muon → Muon | 960 | 0.00090393085 | 1.7181 ± 0.0005 | 1.1481 ± 0.0086 | 0.0826 ± 0.0045 |
| Muon → Muon | 1,920 | 0.00090393085 | 1.7899 ± 0.0006 | 1.3258 ± 0.0010 | 0.0771 ± 0.0084 |
| Muon → Muon | 3,200 | 0.00090393085 | 1.8373 ± 0.0005 | 1.4618 ± 0.0067 | 0.0612 ± 0.0067 |

[All five horizon means and SDs](../results/sparsity_long_starcoderdata_e16/selected_endpoint_means.csv) ·
[Raw selected endpoints and paths](../results/sparsity_long_starcoderdata_e16/selected_endpoints.csv).

![Learning–forgetting endpoints and signed replay reduction](../results/sparsity_long_starcoderdata_e16/selected_endpoint_curves.png)

## Changes with horizon and learning rate

All twelve seed-level learning curves move forward from 960 to 1,920
to 3,200 steps. Three optimizer pairs retain their original 960-step
winning rate at both long horizons. Their mean forgetting rises over
both extensions; the AdamW→AdamW curve differs because the chosen
long-horizon rate is half the original.

| AdamW → AdamW | LR | L | F |
|---|---:|---:|---:|
| Original 960 | .0010913073 | 1.72607 | 1.12910 |
| 1,920 at old LR | .0010913073 | 1.78852 | 1.33347 |
| 1,920 at selected LR | .0005456537 | 1.79684 | .81779 |
| 3,200 at old LR | .0010913073 | 1.83737 | 1.43513 |
| 3,200 at selected LR | .0005456537 | 1.84547 | .94161 |

At 1,920, halving the LR improves learning by .00832 nats/token at
the same horizon and reduces forgetting by .51568. Both long
selected points improve learning and reduce forgetting relative to
the original 960-step point. At a fixed old LR, every pair exhibits
increasing mean learning and forgetting as the long budget grows.
The LR-dependent change resembles the
[E4 StarCoderData AdamW-matched case](sparsity_long_starcoderdata_e1_e4.md).

[Same-LR anchor controls](../results/sparsity_long_starcoderdata_e16/anchor_lr_comparison.csv).

## Endpoint F(1.50) and fixed-budget mismatch

The joint learning support over the twelve E16 seed curves expands
from [1.31260, 1.66200] to [1.31260, 1.79455]. The minimum forgetting
among eligible endpoints and adjacent horizon crossings at
\(L\geq 1.50\) retains exactly the same source brackets and weights
for all twelve seed curves. No long endpoint changes this result,
which agrees with the original
[cross-sparsity data](cross_sparsity_matched_learning_and_routing.md).

| Available horizons | AdamW → AdamW | AdamW → Muon | Muon → AdamW | Muon → Muon |
|---|---:|---:|---:|---:|
| Original three | .56663 ± .01406 | .81550 ± .01240 | .75453 ± .02125 | .67203 ± .00702 |
| Extended five | .56663 ± .01406 | .81550 ± .01240 | .75453 ± .02125 | .67203 ± .00702 |

The switched-minus-matched penalties are +.24887 for AdamW-pretrained
and +.08250 for Muon-pretrained models at this threshold.

[Per-seed selections and replay decomposition](../results/sparsity_long_starcoderdata_e16/matched_F_at_1p50.csv).

Mean switched-minus-matched changes at a fixed budget are:

| Pretraining optimizer | Horizon | ΔL | ΔF | ΔR |
|---|---:|---:|---:|---:|
| AdamW | 960 | +.03086 | −.25975 | −.02952 |
| AdamW | 1,920 | +.03324 | +.23485 | +.01930 |
| AdamW | 3,200 | +.03262 | +.26014 | −.01131 |
| Muon | 960 | −.05580 | −.13006 | +.01379 |
| Muon | 1,920 | −.04784 | −.17759 | +.02137 |
| Muon | 3,200 | −.04265 | −.16940 | +.01770 |

All three paired FT seeds agree on the sign of ΔF in every row.
For AdamW bases, the switch yields more learning at all three
horizons but changes from less forgetting at 960 to more forgetting
at the long horizons. This accompanies the change in the selected
AdamW-matched LR. For Muon bases, switching learns less and forgets
less at all three displayed budgets. Both these fixed-budget results
coexist with the positive minimum-F penalties at \(\ell_0=1.50\).

[Per-seed fixed-budget contrasts](../results/sparsity_long_starcoderdata_e16/paired_optimizer_switches.csv).

## Signed replay changes

At 960, all twelve selected runs have positive R. By 1,920 two of the
six AdamW-pretrained runs have negative R, one from each FT optimizer.
At 3,200, **all six AdamW-pretrained and no Muon-pretrained selected
runs have negative R**. The corresponding cell means are −.02269
(AdamW→AdamW), −.03400 (AdamW→Muon), +.07895 (Muon→AdamW) and +.06124
(Muon→Muon). Every 3,200-step reverse-order loss contrast is positive.

The original hard assignments thus become harmful at the long E16
budget for the AdamW bases, while they remain useful for the Muon
bases. E4 exhibited adverse replay for all twelve selected 3,200-step
states, so the adverse long-horizon effect extends to E16 but is
optimizer-dependent in this cohort. The contrast is an intervention
on hard assignments in the current model with its current gate
probabilities. It does not isolate all effects mediated by the router,
and the rich long-horizon routing arrays remain to be analyzed.

## Repeated short controls

The coordinator checked all 36 original same-LR short controls against
the corresponding repeated short branches. The original Nazar pilot
points remain authoritative in these extended curves. Maximum absolute
differences are:

| Horizon | Max abs ΔL | Max abs ΔF | Max abs ΔR |
|---:|---:|---:|---:|
| 60 | .014667 | .018343 | .003766 |
| 240 | .001408 | .035679 | .003684 |
| 960 | .001420 | .011813 | .038383 |

The 960-step R discrepancy is sizable relative to some replay
reductions. For example, AdamW→Muon R averages .03140 on the original
960-step runs and .04667 on the repeated short controls. These repeated
measurements do not add independent FT seeds and are retained
separately. The observation warrants particular care interpreting
small replay differences across the old and new horizons.

[All repeated-control differences](../results/sparsity_long_starcoderdata_e16/short_control_differences.csv).

The E16 long StarCoderData pilot is complete subject to the single
pretraining seed and the chosen rates. Its WikiText extension and
subsequent pretraining-seed replication are separate stages.
