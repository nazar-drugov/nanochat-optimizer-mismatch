# WikiText-103 long-horizon pilot — E=1 dense control

**2026-12-01.** The E1 seed-42 WikiText extension completed at 03:49
Eastern. All 285 extension branches have verified W&B histories.
The selected long-horizon LR is markedly lower than the
original 720-step LR for every optimizer pair. At the selected rate,
learning improves throughout for Muon→AdamW but declines from 1,920
to 3,200 steps for the other three pairs. Forgetting decreases over
that final horizon extension in all four pairs. The fixed-learning
result at \(\ell_0=0.25\) is unchanged for all seeds. The dense control has
exactly zero hard-route replay reduction, demonstrating that the
backward learning movement and mismatch effects here do not require a
changing router.

## Scope and verification

Two pinned 3B-token dense-control pretrained bases (AdamW and Muon,
seed 42, step 11,445) are each fine-tuned with both optimizers and three
paired FT seeds (1–3). E1 disables routing losses and routes every token
to the sole expert. Each LR trial branches at 60, 240, 720, 1,920 and
3,200 steps, with its own final 20% linear decay after an eight-step
warmup. The long horizons process 125,829,120 and 209,715,200 tokens
under the approved multi-epoch WikiText protocol.

| Initial branches | Boundary-extension branches | Total verified | Runs per long horizon |
|---:|---:|---:|---:|
| 180 | 105 (seven LR cells) | 285 | 57 |

The initial LR grid tests ¼×, ½× and 1× the corresponding original
720-step winning LR. Both long-horizon analyses report
`grid_brackets_optima`. All eight winning cells have a tested neighbor
on each side and three completed finite FT seeds. The selected rate
minimizes mean final D1 loss among tested rates for its pair and horizon.

The independent source audit checked all 285 completed extension
result/config records and 12 original 720-step winners. The source files
agree on the horizon, checkpoint schedule, pinned base hash and
evaluation identity. D0 and D1 hashes and packing, the WikiText
training-file hash and all fifteen horizon-by-FT-seed data fingerprints
match across optimizer arms and rates. Each endpoint evaluation NPZ
exists. The lead agent independently verified 285/285 WikiText W&B
histories against saved result digests, steps and summaries (540/540
including E1 StarCoderData). This source audit reads saved scalar
measurements and does not repeat inference or reduce the endpoint arrays.

[Per-run sweep and artifact paths](../results/sparsity_long_wikitext_e1/sweep_endpoints.csv) ·
[Source analysis hashes and provenance](../results/sparsity_long_wikitext_e1/provenance.json).

## Selected endpoints

L and F are learning and forgetting in nats/token. R is signed replay
reduction (natural minus replay D0 loss). Values are mean ± sample SD
across three FT seeds conditional on the single pretrained base.

| Pre → FT | Steps | Selected LR | L | F | R |
|---|---:|---:|---:|---:|---:|
| AdamW → AdamW | 720 | 0.00084346888 | 0.3892 ± 0.0004 | 0.3513 ± 0.0021 | 0.0000 ± 0.0000 |
| AdamW → AdamW | 1,920 | 0.00042173444 | 0.4329 ± 0.0027 | 0.3939 ± 0.0014 | 0.0000 ± 0.0000 |
| AdamW → AdamW | 3,200 | 0.00010543361 | 0.4211 ± 0.0012 | 0.3118 ± 0.0006 | 0.0000 ± 0.0000 |
| AdamW → Muon | 720 | 0.00088577572 | 0.4022 ± 0.0003 | 0.3716 ± 0.0037 | 0.0000 ± 0.0000 |
| AdamW → Muon | 1,920 | 0.00044288786 | 0.4348 ± 0.0029 | 0.4124 ± 0.0016 | 0.0000 ± 0.0000 |
| AdamW → Muon | 3,200 | 0.00011072197 | 0.4223 ± 0.0013 | 0.3209 ± 0.0000 | 0.0000 ± 0.0000 |
| Muon → AdamW | 720 | 0.00084346888 | 0.3296 ± 0.0005 | 0.4148 ± 0.0070 | 0.0000 ± 0.0000 |
| Muon → AdamW | 1,920 | 0.00042173444 | 0.4022 ± 0.0019 | 0.4140 ± 0.0013 | 0.0000 ± 0.0000 |
| Muon → AdamW | 3,200 | 0.00021086722 | 0.4106 ± 0.0014 | 0.3976 ± 0.0010 | 0.0000 ± 0.0000 |
| Muon → Muon | 720 | 0.00088577572 | 0.3903 ± 0.0003 | 0.3765 ± 0.0022 | 0.0000 ± 0.0000 |
| Muon → Muon | 1,920 | 0.00044288786 | 0.4239 ± 0.0036 | 0.4266 ± 0.0047 | 0.0000 ± 0.0000 |
| Muon → Muon | 3,200 | 0.00011072197 | 0.4139 ± 0.0010 | 0.3255 ± 0.0005 | 0.0000 ± 0.0000 |

[All five horizon means and SDs](../results/sparsity_long_wikitext_e1/selected_endpoint_means.csv) ·
[Raw selected endpoint values and paths](../results/sparsity_long_wikitext_e1/selected_endpoints.csv).

![Learning–forgetting endpoint curves and signed replay reduction](../results/sparsity_long_wikitext_e1/selected_endpoint_curves.png)

## Changes with horizon and learning rate

The selected LR at 1,920 steps is half the corresponding old 720-step
rate for all optimizer pairs. At 3,200 steps, the winning rate is one
eighth of the old rate in three pairs and one quarter in Muon→AdamW.

Every seed learns more at 1,920 than at 720. Learning then declines in
all nine AdamW→AdamW, AdamW→Muon and Muon→Muon seeds between 1,920
and 3,200, while all three Muon→AdamW seeds improve. Forgetting falls
in all four cell means at 3,200. Muon→AdamW therefore improves both L
and F relative to its 1,920 endpoint, whereas the other three trade
some learning for less forgetting. At the old 720-step LR, all four
mean curves move backwards in learning at 3,200 relative to 1,920 and
forgetting increases.

| Pre → FT | 3,200 L at old LR | 3,200 F at old LR | 3,200 L at selected LR | 3,200 F at selected LR |
|---|---:|---:|---:|---:|
| AdamW → AdamW | .36646 | .77091 | .42108 | .31184 |
| AdamW → Muon | .33268 | .85929 | .42230 | .32087 |
| Muon → AdamW | .37090 | .79360 | .41056 | .39761 |
| Muon → Muon | .32263 | .88485 | .41388 | .32553 |

Independent LR retuning mitigates much of the held-out deterioration.
The dense E1 results show that some adverse long-horizon learning
behavior is possible even when routing is fixed structurally. They
parallel the [E4 WikiText extension](sparsity_long_wikitext_e4.md), with
one qualification: the Muon→AdamW arm improves more decisively at E1
between the two long horizons. The present comparison does not identify
the specific non-routing mechanism behind the multi-epoch decline.

[Same-LR anchor controls](../results/sparsity_long_wikitext_e1/anchor_lr_comparison.csv).

## Endpoint F(0.25) and fixed-budget mismatch

The joint learning support over all twelve seed curves expands from
[.16986, .32901] to [.16986, .40895]. Using the minimum of F over
\(L \geq 0.25\) and all adjacent horizon crossings, the exact source
brackets, interpolation weights and minimum values remain identical
for all twelve curves. This agrees with the original
[cross-sparsity results](cross_sparsity_matched_learning_and_routing.md).

| Available horizons | AdamW → AdamW | AdamW → Muon | Muon → AdamW | Muon → Muon |
|---|---:|---:|---:|---:|
| Original three | .21542 ± .00026 | .25175 ± .00288 | .25785 ± .00240 | .26231 ± .00128 |
| Extended five | .21542 ± .00026 | .25175 ± .00288 | .25785 ± .00240 | .26231 ± .00128 |

At this threshold, switching a pretrained AdamW model increases F by
.03633 nats/token, while switching a pretrained Muon model **reduces
F by .00446**. The small negative Muon-base effect persists under
the addition of independently decayed long endpoints and is conditional
on this base seed.

[Per-seed selections and replay decomposition](../results/sparsity_long_wikitext_e1/matched_F_at_0p25.csv).

At fixed budget, switched minus matched changes are:

| Pretraining optimizer | Horizon | ΔL | ΔF | ΔR |
|---|---:|---:|---:|---:|
| AdamW | 720 | +.01294 | +.02023 | .00000 |
| AdamW | 1,920 | +.00196 | +.01851 | .00000 |
| AdamW | 3,200 | +.00122 | +.00903 | .00000 |
| Muon | 720 | −.06070 | +.03836 | .00000 |
| Muon | 1,920 | −.02173 | −.01261 | .00000 |
| Muon | 3,200 | −.00332 | +.07208 | .00000 |

All three paired seeds agree on the sign of ΔF in each row. The
AdamW-base switch increases forgetting at every displayed horizon,
with the gap shrinking as the budget increases. The Muon-base switch
reduces learning at all three horizons and reduces forgetting only
at 1,920. These fixed-budget contrasts are distinct from minimum
forgetting at a specified learning level.

[Per-seed fixed-budget contrasts](../results/sparsity_long_wikitext_e1/paired_optimizer_switches.csv).

## Structural replay control and short repeats

Every extension branch satisfies R=0, reverse-order loss contrast=0,
and F_fixed=F exactly. The zero replay contrast follows from the
single-expert architecture. The fixed-learning mismatch penalties,
including the negative Muon-base case, consequently cannot be assigned
to altered hard expert identities in E1.

The coordinator checked all 36 same-LR short controls against their
original runs. Maximum absolute differences are small, and the
original independently selected short points remain authoritative in
the extended endpoint curves.

| Horizon | Max abs ΔL | Max abs ΔF | Max abs ΔR |
|---:|---:|---:|---:|
| 60 | .001712 | .001467 | .000000 |
| 240 | .000654 | .000718 | .000000 |
| 720 | .000415 | .002484 | .000000 |

[All repeated-control differences](../results/sparsity_long_wikitext_e1/short_control_differences.csv).

These results finish the E1 multi-epoch WikiText pilot. All uncertainty
shown is conditional on one pretrained base per optimizer. Broader
pretraining-seed uncertainty awaits the approved replication workflow.
