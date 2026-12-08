# Paper figures and tables

Print-size versions of the main results, generated from the same audited tables as the
[consolidated report](../replicated_router_mechanism_evidence.md). Use the PDFs in LaTeX; the PNGs are previews.
Captions and text are left to the authors. The notes below list what each caption needs to state.

| File | Question | Width | Replaces in the report |
|---|---|---|---|
| `q1_forgetting_by_sparsity` (headline) | 1 | text (6.3 in) | Figure 3 |
| `q1_tradeoff` | 1 | text | Figures 1–2 |
| `appendix_tradeoff_all_lengths` | 1 | text | Figures 1–2, all run lengths |
| `q1_forgetting_table` | 1 | column (3.03 in) | Figure 3 |
| `q1_mismatch_gap` | 1 | column | Figure 3 |
| `appendix_learning_by_steps` | 1 | text | Figures 4 and 6 |
| `appendix_gap_by_target` | 1 | text | new |
| `appendix_target_table` | 1 | column | new |
| `q2_router_effects` | 2 | text | Figure 18 |
| `q2_router_correlation_table` | 2 | column | Table 15 |
| `q3_replay` | 3 | text | Figures 26–29 |
| `appendix_replay_by_sparsity` | 3 | text | Figures 26–27 |
| `appendix_expert_change` | 3 | text | new |
| `appendix_expert_change_table` | 3 | column | same data as `appendix_expert_change` |

Widths assume the standard ACL two-column layout (`acl-ieee.sty` is not in this repository).
Colors: blue = AdamW-pretrained, orange = Muon-pretrained. In the trade-off figures and `q3_replay`, solid lines with
filled markers are matched optimizers and dashed lines with open markers are mismatched.

## What each caption needs to state

- **`q1_forgetting_by_sparsity`**: F at the ℓ₀ in each panel title, by number of experts. Mean ± SD over three bases. The
  lines are offset horizontally for legibility. The y-axes differ and do not start at zero. The gap is a paired
  comparison within each base, so overlapping bars do not imply that there is no effect.
- **`appendix_learning_by_steps`**: learning at the end of separately decayed runs, each at its own selected learning
  rate. Log step axis. Mean ± SD over three bases. Shaded: WikiText runs beyond one epoch.
- **`q1_tradeoff`**: each point is the end of a separately decayed run at its own selected learning rate, not a
  moment in one run. Lines connect adjacent run lengths, which the figure does not label: 60, 240, 960, 1,920 and
  3,200 steps (StarCoderData) and 60, 240 and 720 steps (WikiText), always increasing from left to right. Mean ± SD over three pretrained bases (each averaged
  over three fine-tuning seeds). Dotted line: the learning target
  ℓ₀ (1.50 StarCoderData, 0.25 WikiText-103). **Only runs within one pass
  over the fine-tuning data are shown:** WikiText stops at 720 steps (0.96 passes), because 1,920 and 3,200 steps are
  2.6 and 4.3 passes; StarCoderData at 3,200 steps is 0.97 passes. State this and point to the appendix version.
  The curves are not monotone, so they are not strict Pareto frontiers.
- **`appendix_tradeoff_all_lengths`**: the same figure with the multi-epoch WikiText runs (60, 240, 720, 1,920 and 3,200
  steps). Here the WikiText curves bend back, so run length does not always increase from left to right.
- **`q1_forgetting_table`**: minimum forgetting F at learning of *at least* ℓ₀, in nats/token. Ω₀ is the pretraining
  and Ω₁ the fine-tuning optimizer, as in `docs/report.tex`. **Bold is the fine-tuning optimizer with lower mean
  forgetting** in each row of a 2×2 block; it is the matched one in 15 of 16 cases (exception: WikiText, E = 4,
  Muon-pretrained). Bold compares means, not significance. Mean ± SD over three bases. Leaving out the multi-epoch
  WikiText runs changes none of these values.
- **`q1_mismatch_gap`**: ΔF is mismatched minus matched F from the same base. Large markers: mean ± SD over three
  bases; small markers: the bases. The two panels have different y-axes.
- **`appendix_gap_by_target`**: ΔF against the learning target ℓ₀, over the range of learning that all runs within one
  epoch cover. Mean ± SD (band) over three bases. Dotted line: the target used in the paper.
- **`appendix_target_table`**: of the 24 bases, how many forget more with the mismatched optimizer at each ℓ₀, with the
  exact two-sided sign-test p-value (uncorrected; the targets reuse the same models). Bold: the target used in the paper.
- **`q2_router_effects`**: mismatched minus matched router metric at matched learning ("switch − match"), measured on
  held-out D₀ and averaged over layers. pp = percentage points. Mean ± SD over three bases. E = 1 has no routing.
- **`q2_router_correlation_table`**: m is the router metric and F is forgetting, both at matched learning.
  *Across settings*, ρ(m, F): do settings with a higher metric forget more? (12 settings: E = 4, 8, 16 × pretraining ×
  fine-tuning optimizer.) *Effect of mismatch*, ρ(Δm, ΔF): where switching optimizer raises the metric more, does it
  also raise forgetting more? (6 switches: E × pretraining optimizer; Δ = mismatched minus matched from the same base,
  for the metric and for forgetting.) Spearman, computed within each pretraining seed, then mean ± SD over the three
  seeds. Sparse models only. "Across settings" pools sparsities, and the metrics themselves rise with E.
- **`q3_replay`**, top: median and interquartile range of χ₁ over nine settings per optimizer pair (E = 4, 8, 16 ×
  three bases, each averaged over three fine-tuning seeds). Bottom: of the 36 settings per run length, how many have a
  95% document-bootstrap interval for the recovered loss above zero (helps), below zero (harms) or including zero
  (insignificant). Real run endpoints on D₀, no interpolation. WikiText at 1,920 and 3,200 steps is
  beyond one epoch. Pooling E hides one exception: on StarCoderData, Muon → AdamW
  at E = 8 is harmed from 1,920 steps on (median χ₁ −12% and −52%) while E = 4 and E = 16 still benefit.

- **`appendix_replay_by_sparsity`**: χ₁ for each E: median and range over the three bases. The y-axis is linear within
  ±20% and logarithmic beyond. Real run endpoints on D₀.
- **`appendix_expert_change`**: relative Frobenius-norm change ‖W − W(base)‖ / ‖W(base)‖ of each expert's three SwiGLU
  matrices at the final step. Markers: mean over experts. Bars: least- to most-changed expert of a layer. Averages over
  layers, three bases and three fine-tuning seeds. Each point is a separate run with its own learning rate. Shaded:
  WikiText runs beyond one epoch. See [the study](../expert_weight_change.md).
- **`appendix_expert_change_table`**: relative Frobenius-norm change of the feed-forward weights at the end of
  fine-tuning. "Least" and "Most" are the least- and most-changed expert of a layer relative to the layer's mean. MoE
  averages E = 4, 8, 16. Averages over layers, optimizer pairs, bases and fine-tuning seeds; runs within one epoch. See
  [the study](../expert_weight_change.md).

## Use

```latex
\usepackage{booktabs,multirow}   % multirow is not yet loaded in docs/report.tex

\begin{table}
  \centering\footnotesize\setlength{\tabcolsep}{3pt}
  \input{q1_forgetting_table}
  \caption{...}
\end{table}

\begin{figure*}
  \includegraphics[width=\textwidth]{q1_tradeoff}   % column figures: \columnwidth in a figure environment
  \caption{...}
\end{figure*}
```

The forgetting table is 3.01 in wide at these settings, so it just fits one column.

Regenerate with `python -m scripts.paper_figures`. Add `--latex <path to tectonic or pdflatex>` to typeset the tables
as PDFs as well. The table PNGs are those PDFs rasterized at 400 dpi.
