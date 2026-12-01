# WikiText-103 long-horizon pilot — E=4

**2026-12-01.** The E=4 seed-42 WikiText extension completed at 00:22
Eastern. All 285 extension branches are successful and have verified W&B
histories. The D1-optimal rates at long horizons are substantially lower
than the 720-step rates. At the selected rates, learning peaks near 1,920
steps for three of the four optimizer pairs and is nearly flat thereafter
for the fourth. The original matched-learning result at \(\ell_0=0.25\)
is unchanged for every seed. Hard-route replay remains beneficial at all
selected long endpoints, unlike E4 StarCoderData.

## Scope and verification

Two pinned 3B-token E4 bases (AdamW and Muon, pretraining seed 42, step
11,445) are each fine-tuned with both optimizers and three paired FT seeds
(1–3). Each trial branches at 60, 240, 720, 1,920 and 3,200 steps, with
its own final 20% linear decay after an eight-step warmup. The long horizons
process 125,829,120 and 209,715,200 tokens respectively. The multi-epoch
WikiText budget uses the previously approved protocol.

| Initial branches | Boundary-extension branches | Total verified | Runs per long horizon |
|---:|---:|---:|---:|
| 180 | 105 (seven LR cells) | 285 | 57 |

The initial grid uses ¼×, ½× and 1× the selected original 720-step LR
within each optimizer pair. Both long-horizon analyses now have
`grid_brackets_optima` status. Each of the eight selected long LR cells
has tested neighbors on both sides and three completed seeds, and the
selected rate minimizes mean final D1 loss among the tested rates.

The independent source audit checked all 285 extension result/config
records and the twelve original 720-step winning records. All completed,
finite results agree with their configurations and selected horizon,
checkpoint schedule, data stream, pinned base SHA256, and endpoint NPZ
existence. D0 and D1 set hashes and packing, the WikiText training-file
hash, and all fifteen horizon-by-FT-seed data fingerprints match across
arms and LRs. The lead agent independently verified 285/285 W&B records
against saved digests, steps and summaries (510/510 including the E4
StarCoderData extension). The audit uses logged evaluation scalars and
does not repeat inference or independently reduce the endpoint arrays.

[Per-run sweep and artifact paths](../results/sparsity_long_wikitext_e4/sweep_endpoints.csv) ·
[Source analysis hashes and provenance](../results/sparsity_long_wikitext_e4/provenance.json).

## Selected endpoints

L and F are learning and forgetting in nats/token. R is signed replay
reduction (natural minus replay D0 loss), and positive R means restoring
base hard assignments helps. Values are mean ± sample SD across three FT
seeds conditional on the single pretrained base.

| Pre → FT | Steps | Selected LR | L | F | R |
|---|---:|---:|---:|---:|---:|
| AdamW → AdamW | 720 | 0.00064013039 | 0.3920 ± 0.0007 | 0.3314 ± 0.0012 | 0.0115 ± 0.0005 |
| AdamW → AdamW | 1,920 | 0.0003200652 | 0.4163 ± 0.0040 | 0.3987 ± 0.0040 | 0.0108 ± 0.0005 |
| AdamW → AdamW | 3,200 | 8.0016299e-05 | 0.4043 ± 0.0020 | 0.3088 ± 0.0003 | 0.0084 ± 0.0003 |
| AdamW → Muon | 720 | 0.00087934019 | 0.4069 ± 0.0009 | 0.3751 ± 0.0049 | 0.0112 ± 0.0010 |
| AdamW → Muon | 1,920 | 0.00021983505 | 0.4172 ± 0.0026 | 0.3283 ± 0.0014 | 0.0099 ± 0.0002 |
| AdamW → Muon | 3,200 | 0.00010991752 | 0.4013 ± 0.0025 | 0.3526 ± 0.0015 | 0.0101 ± 0.0005 |
| Muon → AdamW | 720 | 0.0003200652 | 0.3313 ± 0.0007 | 0.3257 ± 0.0044 | 0.0284 ± 0.0022 |
| Muon → AdamW | 1,920 | 0.0001600326 | 0.3864 ± 0.0018 | 0.3442 ± 0.0017 | 0.0211 ± 0.0005 |
| Muon → AdamW | 3,200 | 8.0016299e-05 | 0.3864 ± 0.0022 | 0.3505 ± 0.0022 | 0.0149 ± 0.0005 |
| Muon → Muon | 720 | 0.00043967009 | 0.3919 ± 0.0002 | 0.3489 ± 0.0022 | 0.0138 ± 0.0009 |
| Muon → Muon | 1,920 | 0.00010991752 | 0.3974 ± 0.0011 | 0.2781 ± 0.0007 | 0.0074 ± 0.0005 |
| Muon → Muon | 3,200 | 5.4958762e-05 | 0.3899 ± 0.0015 | 0.2951 ± 0.0005 | 0.0066 ± 0.0003 |

[All five horizon means and SDs](../results/sparsity_long_wikitext_e4/selected_endpoint_means.csv) ·
[Raw selected endpoint values and paths](../results/sparsity_long_wikitext_e4/selected_endpoints.csv).

![Learning–forgetting endpoint curves and signed replay reduction](../results/sparsity_long_wikitext_e4/selected_endpoint_curves.png)

## Changes with horizon and learning rate

Relative to the original winning rate, the 1,920/3,200-step selected
rates are respectively ½×/⅛× for AdamW fine-tuned from AdamW, ¼×/⅛×
for Muon fine-tuned from AdamW, ½×/¼× for AdamW fine-tuned from Muon,
and ¼×/⅛× for Muon fine-tuned from Muon.

Every seed learns more at 1,920 than at 720 steps. Learning then declines
from 1,920 to 3,200 in 11 of 12 paired-seed comparisons. The Muon→AdamW
mean is practically unchanged (+0.00005 nats/token). At the original
720-step LR, all four mean curves move backwards in learning at
3,200 relative to 1,920, while forgetting increases substantially.
The long-horizon LR selection mitigates this deterioration.

| Pre → FT | 3,200 L at old LR | 3,200 F at old LR | 3,200 L at selected LR | 3,200 F at selected LR |
|---|---:|---:|---:|---:|
| AdamW → AdamW | .22493 | 1.00292 | .40432 | .30882 |
| AdamW → Muon | .10106 | 1.29119 | .40133 | .35263 |
| Muon → AdamW | .30265 | .75273 | .38643 | .35047 |
| Muon → Muon | .05174 | 1.21905 | .38992 | .29511 |

These comparisons hold the budget fixed and show the effect of changing
the selected LR policy within each optimizer pair. The backward learning
movement at the selected LR is consistent with the multi-epoch
validation decline encountered in the original E8 WikiText extension.
The evidence here identifies the held-out outcome and LR dependence;
it cannot uniquely attribute the decline to a particular mechanism.

[Same-LR anchor controls](../results/sparsity_long_wikitext_e4/anchor_lr_comparison.csv).

## Endpoint F(0.25) and fixed-budget mismatch

The joint per-seed learning support expands from [.16965, .33057] to
[.16965, .38529] when all five selected horizons are included. The
restricted minimum of F above \(L \geq 0.25\) uses eligible endpoints
and crossings of adjacent horizon segments, without extrapolation.
The exact source brackets and interpolation weights for all twelve
minima are unchanged and agree with the original
[cross-sparsity results](cross_sparsity_matched_learning_and_routing.md).

| Available horizons | AdamW → AdamW | AdamW → Muon | Muon → AdamW | Muon → Muon |
|---|---:|---:|---:|---:|
| Original three | .19657 ± .00183 | .23016 ± .00197 | .20089 ± .00088 | .23405 ± .00377 |
| Extended five | .19657 ± .00183 | .23016 ± .00197 | .20089 ± .00088 | .23405 ± .00377 |

At this threshold, switching increases F for the AdamW-pretrained model
(+.03359) and **reduces F for the Muon-pretrained model (−.03316)**.
The negative mismatch result persists after adding longer independently
decayed endpoints.

[Per-seed selected brackets and replay decomposition](../results/sparsity_long_wikitext_e4/matched_F_at_0p25.csv).

At fixed budget, switched minus matched changes are:

| Pretraining optimizer | Horizon | ΔL | ΔF | ΔR |
|---|---:|---:|---:|---:|
| AdamW | 720 | +.01487 | +.04364 | −.00025 |
| AdamW | 1,920 | +.00090 | −.07041 | −.00092 |
| AdamW | 3,200 | −.00299 | +.04382 | +.00172 |
| Muon | 720 | −.06058 | −.02314 | +.01464 |
| Muon | 1,920 | −.01103 | +.06612 | +.01364 |
| Muon | 3,200 | −.00349 | +.05536 | +.00822 |

All three paired seeds agree on the sign of ΔF in each row.
Switching an AdamW base helps the forgetting trade-off at 1,920 steps
but increases F at 3,200. Switching a Muon base reduces both learning
and forgetting at 720, while increasing forgetting at the two longer
horizons. Fixed-budget and fixed-learning comparisons therefore yield
different conclusions, with horizon-specific rates and achieved learning
both contributing.

[Per-seed fixed-budget contrasts](../results/sparsity_long_wikitext_e4/paired_optimizer_switches.csv).

## Replay at long horizons

All 24 selected 1,920/3,200 endpoint runs have positive R, in contrast
to the adverse long replay observed in E4 StarCoderData. The long
arm-mean R ranges from .00665 to .02109 nats/token, or 2.3–6.1% of
the corresponding F cell mean. Mean R declines from 720 to 3,200
in all four pairs. The Muon→AdamW arm has the largest R in every
long-horizon comparison, although its replay reduction decreases
from .02840 at 720 to .01487 at 3,200.

The replay contrast measures an intervention on hard assignments in the
current model, with its current gate probabilities. The rich routing
arrays are saved at the recorded endpoint NPZ paths. New long-horizon
token/layer statistics remain to be analyzed.

## Repeated short controls

The coordinator checked all 36 same-LR original short controls against
repeated branches. We retain the original independently selected short
runs in the five-horizon curves, preserving the repeated branches as
controls. Absolute maximum recorded differences are small:

| Horizon | Max abs ΔL | Max abs ΔF | Max abs ΔR |
|---:|---:|---:|---:|
| 60 | .001774 | .000899 | .000619 |
| 240 | .000680 | .003351 | .001721 |
| 720 | .000655 | .003143 | .002466 |

[All repeated-control differences](../results/sparsity_long_wikitext_e4/short_control_differences.csv).

These results finish the E4 multi-epoch WikiText pilot. Broader
pretraining-seed uncertainty awaits the approved replication workflow.
