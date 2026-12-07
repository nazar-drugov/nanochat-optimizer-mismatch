# How much does each expert change during fine-tuning?

**December 6, 2026.** Route replay forces the base model's expert choices on a fine-tuned model. The paper draft justified this by assuming that fine-tuning significantly changes only a fraction of the experts. This study tests that assumption on all 1,440 selected-learning-rate runs.

**Result: the assumption does not hold.** All experts of a layer change by nearly the same amount, in every sparse run, at every run length, on both datasets.

## Design

**Measurement.** For expert i of a layer, ρᵢ = ‖Wᵢ − Wᵢ(base)‖ / ‖Wᵢ(base)‖, the Frobenius norm over the expert's three SwiGLU matrices. The trainer computed ρ from the actual weights during each run. This study reads it at the end of every run, so no training or forward pass was repeated. Fine-tuned weights were not kept, so ρ cannot be recomputed from them.

**Scope.** 24 pretrained bases (E = 1, 4, 8, 16; AdamW and Muon; three seeds) × 2 fine-tuning optimizers × 2 datasets × 5 run lengths × 3 fine-tuning seeds, ten layers each: 104,400 measurements, of which 100,800 are from sparse models (1,080 runs). E = 1 is the dense reference.

Table: Questions and measures. All measures are computed per layer and run, then averaged over layers and fine-tuning seeds.

| Question | Measure |
|---|---|
| 1. How large is the change? | Mean of ρᵢ over experts |
| 2. Is it concentrated in some experts? | SD/mean across experts; least- and most-changed expert relative to the layer mean; number of "unchanged" experts, with ρᵢ below half the layer mean |
| 3. Are experts that matter for the pretraining data protected? | Mean ρᵢ weighted by base-model load on held-out D₀, over the unweighted mean; rank correlation of ρᵢ with the expert's share of fine-tuning tokens |
| 4. Does optimizer mismatch change the weights more? | Mismatched over matched change at equal run length, paired by base; sign test over the nine sparse bases |
| 5. Does a larger change go with a smaller replay benefit? | Spearman correlation between mean change and χ₁ over the 12 sparse settings, within seeds, with a permutation p-value, at each run length |

**Decision rule for question 2.** The assumption is supported for a run if at least half of its experts are unchanged, and contradicted if none are.

**What was known beforehand.** The measures and the rule were fixed after the average change and its average spread had been seen, but before any per-expert, usage, mismatch or replay result was computed. The tests are exploratory and not corrected for multiple comparisons.

## Results

### 1–2. The change is large and spread evenly over experts

Table: Relative weight change at the end of fine-tuning, for runs within one epoch. "MoE" averages E = 4, 8 and 16. The last two columns give the least- and most-changed expert of a layer relative to that layer's mean. Averages over layers, optimizer pairs, bases and fine-tuning seeds.

| Dataset | Steps | Dense | MoE | Least-changed expert | Most-changed expert |
|---|---:|---:|---:|---:|---:|
| StarCoderData | 60 | 16% | 13% | 0.90 | 1.10 |
| StarCoderData | 240 | 26% | 25% | 0.92 | 1.08 |
| StarCoderData | 960 | 53% | 39% | 0.92 | 1.09 |
| StarCoderData | 1,920 | 81% | 50% | 0.92 | 1.09 |
| StarCoderData | 3,200 | 92% | 64% | 0.92 | 1.09 |
| WikiText-103 | 60 | 5% | 4% | 0.93 | 1.09 |
| WikiText-103 | 240 | 13% | 12% | 0.93 | 1.07 |
| WikiText-103 | 720 | 24% | 22% | 0.93 | 1.07 |

![Relative weight change of experts at the end of every run, by sparsity and optimizer pair; bars span the least- to most-changed expert of a layer; shaded WikiText runs exceed one epoch](paper-figures/appendix_expert_change.png)

- **No run supports the assumption (0 of 1,080).** Only 35 of 100,800 expert measurements are below half their layer's mean, all at E = 16. In 1,045 runs there are none.
- **The cut-off does not matter.** Even if "unchanged" meant less than 90% of the layer mean, only 3.9% of experts would qualify, and still no run would have half of them unchanged.
- **The spread between experts is small:** SD/mean is 3–8%, growing with E.
- **MoE experts change less than the dense layers on long StarCoderData runs** (64% against 92% at 3,200 steps).

### 3. Experts used for the pretraining data are not protected

Weighting the change by the base model's load on D₀ gives the same average (ratio 0.999–1.000 in every setting). Experts that receive more fine-tuning tokens do change somewhat more: the rank correlation on StarCoderData rises from 0.04–0.29 at 60 steps to 0.43–0.60 at 3,200. Because the spread between experts is small, this ordering has little effect on size.

### 4. Muon fine-tuning changes the weights more, whichever optimizer did the pretraining

Table: Mismatched over matched weight change at equal run length, for sparse models within one epoch. Cells give the geometric mean ratio and the number of the nine bases in which the mismatched run changes more. 9/9 and 0/9 both correspond to p = 0.004, and 3/9 to p = 0.51 (two-sided sign test).

| Dataset | Steps | AdamW → Muon over AdamW → AdamW | Muon → AdamW over Muon → Muon |
|---|---:|---:|---:|
| StarCoderData | 60 | 1.37 (9/9) | 0.28 (0/9) |
| StarCoderData | 240 | 1.52 (9/9) | 0.64 (0/9) |
| StarCoderData | 960 | 1.02 (3/9) | 0.63 (0/9) |
| StarCoderData | 1,920 | 1.53 (9/9) | 0.64 (0/9) |
| StarCoderData | 3,200 | 1.54 (9/9) | 0.64 (0/9) |
| WikiText-103 | 60 | 2.16 (9/9) | 0.43 (0/9) |
| WikiText-103 | 240 | 1.47 (9/9) | 0.52 (0/9) |
| WikiText-103 | 720 | 1.54 (9/9) | 0.62 (0/9) |

This is an effect of the fine-tuning optimizer and its selected learning rate, not of mismatch. In particular, Muon → AdamW changes the weights *less* than Muon → Muon and still forgets more at matched learning in most settings. The size of the weight change therefore does not explain the mismatch penalty.

### 5. Weight change does not consistently predict the replay benefit

Table: Spearman correlation between mean weight change and the share of forgetting recovered by replay (χ₁) over the 12 sparse settings, averaged over pretraining seeds, with a permutation p-value.

| Dataset | Steps | ρ | p | Median χ₁ |
|---|---:|---:|---:|---:|
| StarCoderData | 60 | +0.34 | 0.13 | +6.1% |
| StarCoderData | 240 | −0.69 | 0.004 | +7.9% |
| StarCoderData | 960 | −0.39 | 0.14 | +5.4% |
| StarCoderData | 1,920 | +0.06 | 0.84 | +3.7% |
| StarCoderData | 3,200 | +0.01 | 0.98 | −3.0% |
| WikiText-103 | 60 | +0.17 | 0.47 | +3.2% |
| WikiText-103 | 240 | −0.40 | 0.11 | +4.6% |
| WikiText-103 | 720 | −0.65 | 0.003 | +4.3% |

Across run lengths, replay turns harmful on StarCoderData as the weights move furthest. But at a fixed run length the association is inconsistent, and it is absent at 1,920 and 3,200 steps, where most of the harm occurs. The size of the weight change alone does not explain which models replay harms.

## What this means for the paper

- **Remove the claim that fine-tuning changes only a fraction of the experts**, and the argument from domain specialization that supports it.
- **Do not use a low load TV as evidence that the base routes remain appropriate.** TV compares total loads and can be zero while every token changes expert.
- **State the validity condition as a limitation.** Replay pairs the base model's routes with experts that have all changed. It remains a well-defined intervention on the fine-tuned model, but the base routes need not suit the changed experts.

## Limitations

- ρ measures the size of the change, not its effect on the expert's output. Two changes of equal size can matter very differently.
- The comparison with "only a fraction changes" is relative to the layer mean. It does not say what absolute change would be negligible.
- Learning rates are selected separately for each optimizer pair and run length, so comparisons across pairs and lengths include learning-rate differences.
- Three pretrained bases per setting; the sign tests pool the three sparsities.
- Runs beyond one epoch on WikiText-103 (1,920 and 3,200 steps) are in the data files but not in the tables above. Their conclusions on questions 1–3 are the same; on question 4 they show no consistent difference.

## Reproducing this

`python -m scripts.expert_weight_change` ([source](../scripts/expert_weight_change.py), [tests](../tests/test_expert_weight_change.py)) runs from the committed [per-expert endpoint table](../results/expert_weight_change/endpoint_experts.csv.gz). That table was extracted from the audited route reductions, whose hashes are in the [provenance file](../results/expert_weight_change/provenance.json), and agrees with the mean and spread logged by the trainer for all 1,440 runs. The tests include synthetic cases in which only some experts change, to confirm that the method would detect it. The measurement itself is tested on a real model in [test_finetune.py](../tests/test_finetune.py).

Outputs: [summary by E](../results/expert_weight_change/summary.csv) · [by optimizer pair](../results/expert_weight_change/summary_by_pair.csv) · [decision rule](../results/expert_weight_change/concentration.csv) · [mismatch tests](../results/expert_weight_change/mismatch_tests.csv) · [replay association](../results/expert_weight_change/replay_association.csv) · [paper figure](paper-figures/appendix_expert_change.png) · [paper table](paper-figures/appendix_expert_change_table.tex).
