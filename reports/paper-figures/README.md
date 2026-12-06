# Paper figures and tables

Print-size versions of the main results, generated from the same audited tables as the
[consolidated report](../replicated_router_mechanism_evidence.md). Use the PDFs in LaTeX; the PNGs are previews.
Captions and text are left to the authors. The notes below list what each caption needs to state.

| File | Question | Width | Replaces in the report |
|---|---|---|---|
| `q1_tradeoff` | 1 | text (6.3 in) | Figures 1–2 |
| `q1_forgetting_table` | 1 | column (3.03 in) | Figure 3 |
| `q1_mismatch_gap` | 1 | column | Figure 3 |
| `q2_router_effects` | 2 | text | Figure 18 |
| `q2_router_correlation_table` | 2 | column | Table 15 |
| `q3_replay` | 3 | text | Figures 26–29 |

Widths assume the standard ACL two-column layout (`acl-ieee.sty` is not in this repository).
Colors: blue = AdamW-pretrained, orange = Muon-pretrained. In `q1_tradeoff` and `q3_replay`, solid lines with
filled markers are matched optimizers and dashed lines with open markers are mismatched.

## What each caption needs to state

- **`q1_tradeoff`**: each point is the end of a separately decayed run at its own selected learning rate, not a
  moment in one run. Marker size increases with run length. Mean ± SD over three pretrained bases (each averaged
  over three fine-tuning seeds). Dotted line: the learning target ℓ₀ (1.50 StarCoderData, 0.25 WikiText-103). SC and
  WT in the legend are the two datasets. The curves are not monotone, so they are not strict Pareto frontiers.
- **`q1_forgetting_table`**: minimum forgetting F at learning of *at least* ℓ₀, in nats/token. Ω₀ is the pretraining
  and Ω₁ the fine-tuning optimizer, as in `docs/report.tex`. **Bold marks matched optimizers, not the best value.**
  Mean ± SD over three bases.
- **`q1_mismatch_gap`**: ΔF is mismatched minus matched F from the same base. Large markers: mean ± SD over three
  bases; small markers: the bases. The two panels have different y-axes.
- **`q2_router_effects`**: mismatched minus matched router metric at matched learning ("switch − match"), measured on
  held-out D₀ and averaged over layers. pp = percentage points. Mean ± SD over three bases. E = 1 has no routing.
- **`q2_router_correlation_table`**: Spearman correlation with F (12 conditions) and ΔF (6 switches), computed within
  each pretraining seed, then mean ± SD over the three seeds. Sparse models only. The F columns pool E = 4, 8, 16.
- **`q3_replay`**, top: median and interquartile range of χ₁ over nine settings per optimizer pair (E = 4, 8, 16 ×
  three bases, each averaged over three fine-tuning seeds). Bottom: of the 36 settings per run length, how many have a
  95% document-bootstrap interval for the recovered loss above zero (helps), below zero (harms) or including zero
  (unclear). Real run endpoints on D₀, no interpolation. Pooling E hides one exception: on StarCoderData, Muon → AdamW
  at E = 8 is harmed from 1,920 steps on (median χ₁ −12% and −52%) while E = 4 and E = 16 still benefit.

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
