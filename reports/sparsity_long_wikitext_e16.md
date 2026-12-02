# WikiText-103 long-horizon pilot — E=16

**2026-12-02.** E16's seed-42 WikiText extension completed at 09:15
Eastern, finishing the long-horizon pilot phase across all four expert
counts. All 315 branches have verified W&B histories. Selected LR falls markedly with training horizon. Even with
horizon-specific retuning, all twelve seed-level curves learn less at
3,200 than at 1,920 steps. At the old 720-step LR, three of four
optimizer-pair means exhibit negative learning at 3,200 steps. The
matched-learning result at \(\ell_0=0.25\) remains unchanged in every
seed. Hard-route replay remains beneficial at the selected long
WikiText endpoints.

## Scope and verification

Two pinned 3B-token E16 pretrained bases (AdamW and Muon, seed 42, step
11,445) are each fine-tuned with both optimizers and three paired FT
seeds (1–3). Each LR trial branches at 60, 240, 720, 1,920 and 3,200
steps, with its own final 20% linear decay after eight warmup steps.
The 1,920- and 3,200-step horizons process 125,829,120 and 209,715,200
tokens respectively under the approved multi-epoch WikiText protocol.

| Initial branches | Boundary-extension branches | Total verified | Runs per long horizon |
|---:|---:|---:|---:|
| 180 | 135 (nine LR cells) | 315 | 63 |

The initial grid tests ¼×, ½× and 1× the original 720-step winning LR.
Both long-horizon analyses now have `grid_brackets_optima` status. All
eight new winners have tested neighbors on both sides and three
completed finite FT seeds. Each selected rate minimizes mean final D1
loss among the tested rates for its optimizer pair and horizon.

The original E16 pilot was performed on Nazar's account; the extension
is on Harry's account and retains the pinned pretrained model hashes.
The independent source audit checked all 315 extension result/config
pairs and all twelve original 720-step winners on Nazar's account.
Each record agrees with its configuration, horizon, data stream,
checkpoint schedule and base SHA256. D0/D1 evaluation hashes and
packing, the WikiText training-file hash and all fifteen
horizon-by-FT-seed data fingerprints match across arms and LRs. Every
endpoint evaluation NPZ exists. The lead agent independently verified
315/315 WikiText W&B records against saved digests, steps and summaries
(540/540 including E16 StarCoderData). This source audit reads saved
scalars and does not rerun inference or reduce the endpoint arrays.

[Per-run sweep and artifact paths](../results/sparsity_long_wikitext_e16/sweep_endpoints.csv) ·
[Source analyses and hashes](../results/sparsity_long_wikitext_e16/provenance.json).

## Selected endpoints

L and F are learning and forgetting in nats/token. R is signed replay
reduction (natural minus replay D0 loss), so positive R means restoring
base hard assignments helps. The statistics are mean ± sample SD
across three FT seeds conditional on the single pretrained base.

| Pre → FT | Steps | Selected LR | L | F | R |
|---|---:|---:|---:|---:|---:|
| AdamW → AdamW | 720 | 0.00054565367 | 0.3887 ± 0.0003 | 0.3381 ± 0.0018 | 0.0212 ± 0.0017 |
| AdamW → AdamW | 1,920 | 0.00013641342 | 0.3920 ± 0.0019 | 0.3152 ± 0.0007 | 0.0176 ± 0.0001 |
| AdamW → AdamW | 3,200 | 6.8206708e-05 | 0.3796 ± 0.0023 | 0.3377 ± 0.0009 | 0.0175 ± 0.0003 |
| AdamW → Muon | 720 | 0.00090393085 | 0.4068 ± 0.0005 | 0.4093 ± 0.0031 | 0.0214 ± 0.0010 |
| AdamW → Muon | 1,920 | 0.00011299136 | 0.3876 ± 0.0020 | 0.2880 ± 0.0031 | 0.0152 ± 0.0003 |
| AdamW → Muon | 3,200 | 5.6495678e-05 | 0.3777 ± 0.0015 | 0.3097 ± 0.0004 | 0.0152 ± 0.0001 |
| Muon → AdamW | 720 | 0.00027282683 | 0.3389 ± 0.0003 | 0.2811 ± 0.0022 | 0.0209 ± 0.0010 |
| Muon → AdamW | 1,920 | 0.00013641342 | 0.3702 ± 0.0017 | 0.3378 ± 0.0013 | 0.0189 ± 0.0014 |
| Muon → AdamW | 3,200 | 3.4103354e-05 | 0.3580 ± 0.0013 | 0.2744 ± 0.0023 | 0.0086 ± 0.0001 |
| Muon → Muon | 720 | 0.00045196543 | 0.3930 ± 0.0006 | 0.2953 ± 0.0019 | 0.0149 ± 0.0020 |
| Muon → Muon | 1,920 | 0.00011299136 | 0.3746 ± 0.0024 | 0.2974 ± 0.0027 | 0.0112 ± 0.0009 |
| Muon → Muon | 3,200 | 5.6495678e-05 | 0.3588 ± 0.0026 | 0.3257 ± 0.0032 | 0.0108 ± 0.0007 |

[All five horizon means and SDs](../results/sparsity_long_wikitext_e16/selected_endpoint_means.csv) ·
[Raw selected endpoint values and source paths](../results/sparsity_long_wikitext_e16/selected_endpoints.csv).

![Learning–forgetting endpoint curves and signed replay reduction](../results/sparsity_long_wikitext_e16/selected_endpoint_curves.png)

## Changes with horizon and learning rate

The selected 1,920/3,200-step LR multipliers relative to the pair's
original 720-step optimum are ¼×/⅛× for AdamW→AdamW, ⅛×/1⁄16× for
AdamW→Muon, ½×/⅛× for Muon→AdamW and ¼×/⅛× for Muon→Muon. These
rates are substantially lower than the original winners.

All six Muon-fine-tuned runs learn less at 1,920 than at 720 steps,
even though their LR was reselected to minimize held-out D1 loss.
The six AdamW-fine-tuned runs improve between those horizons. From
1,920 to 3,200 all twelve runs learn less despite the further LR
reduction. In three of four pairs, all three 3,200-step seeds learn
less than at the original 720-step point; Muon→AdamW is the exception.
This is a stronger long-horizon decline than the
[E1](sparsity_long_wikitext_e1.md) and
[E4](sparsity_long_wikitext_e4.md) pilots, where three of four cell
means declined between the long horizons.

Continuing at the old LR is particularly harmful:

| Pre → FT | 3,200 L at old LR | 3,200 F at old LR | 3,200 L at selected LR | 3,200 F at selected LR |
|---|---:|---:|---:|---:|
| AdamW → AdamW | −.08347 | 1.45917 | .37958 | .33769 |
| AdamW → Muon | −.47824 | 2.23277 | .37774 | .30972 |
| Muon → AdamW | .12239 | 1.00322 | .35802 | .27440 |
| Muon → Muon | −.51705 | 2.02490 | .35883 | .32566 |

Negative L here means the averaged final D1 loss exceeds the
pretrained baseline loss. Retuning recovers substantial positive
learning and reduces forgetting by .73–1.92 nats/token relative to
the old-LR 3,200 runs. These held-out outcomes reflect both training
budget and LR policy. The data do not isolate the mechanism of the
multi-epoch validation decline.

[Same-LR anchor controls](../results/sparsity_long_wikitext_e16/anchor_lr_comparison.csv).

## Endpoint F(0.25) and fixed-budget mismatch

The joint learning support over the twelve E16 seed curves expands
from [.16416, .33859] to [.16416, .36863]. At the original matched
learning threshold, the restricted minimum of F above
\(L\geq 0.25\), evaluated over eligible endpoints and adjacent horizon
crossings, retains exactly the same source brackets and interpolation
weights in all twelve curves. The result agrees with the original
[cross-sparsity analysis](cross_sparsity_matched_learning_and_routing.md).

| Available horizons | AdamW → AdamW | AdamW → Muon | Muon → AdamW | Muon → Muon |
|---|---:|---:|---:|---:|
| Original three | .19827 ± .00496 | .25159 ± .00500 | .21076 ± .00030 | .18419 ± .00043 |
| Extended five | .19827 ± .00496 | .25159 ± .00500 | .21076 ± .00030 | .18419 ± .00043 |

Switched-minus-matched minimum forgetting at this threshold is
+.05332 for AdamW-pretrained and +.02657 for Muon-pretrained models.
Both mismatch penalties remain positive.

[Per-seed selected brackets and replay decomposition](../results/sparsity_long_wikitext_e16/matched_F_at_0p25.csv).

At a fixed budget, switched-minus-matched changes are:

| Pretraining optimizer | Horizon | ΔL | ΔF | ΔR |
|---|---:|---:|---:|---:|
| AdamW | 720 | +.01815 | +.07126 | +.00019 |
| AdamW | 1,920 | −.00442 | −.02726 | −.00237 |
| AdamW | 3,200 | −.00184 | −.02797 | −.00221 |
| Muon | 720 | −.05414 | −.01415 | +.00593 |
| Muon | 1,920 | −.00436 | +.04046 | +.00776 |
| Muon | 3,200 | −.00081 | −.05126 | −.00216 |

Every paired seed has the same sign of ΔF within each row. At 3,200
steps both switching directions reduce forgetting while losing a
small amount of mean learning. This fixed-budget result differs from
the two positive mismatch penalties at fixed minimum learning.

[Per-seed fixed-budget contrasts](../results/sparsity_long_wikitext_e16/paired_optimizer_switches.csv).

## Replay and short controls

All 24 selected 1,920/3,200 endpoint runs have positive R, unlike
the AdamW-pretrained E16 StarCoderData results at 3,200. Long-horizon
mean replay reduction ranges from .00864 to .01893 nats/token, or
3.1–5.6% of the corresponding cell mean F. The four 3,200-step cell
means for R are lower than their 720-step values. The largest decline
is for Muon→AdamW, from .02088 at 720 to .00864 at 3,200. Replay here
changes hard assignments while retaining the current model's gate
probabilities and cannot isolate all effects mediated by the router.

The coordinator verified all 36 repeated short same-LR controls
against original Nazar runs, including their data and configuration
identities. The original selected points remain authoritative in the
extended endpoint curves. The maximum absolute repeated differences
are:

| Horizon | Max abs ΔL | Max abs ΔF | Max abs ΔR |
|---:|---:|---:|---:|
| 60 | .000254 | .002763 | .001213 |
| 240 | .000361 | .004994 | .001474 |
| 720 | .000498 | .005037 | .002594 |

[All repeated-control differences](../results/sparsity_long_wikitext_e16/short_control_differences.csv).

This milestone completes the E16 seed-42 long-horizon pilot for both
corpora. The rich long-endpoint routing arrays remain available for
subsequent analysis. The approved pretraining-seed replication is
needed to quantify variation across pretrained initializations.
