"""Paper versions of the main figures and tables, written to reports/paper-figures/.

Reads only the audited summary tables; no estimate is recomputed differently
from the consolidated report. Figures are drawn at their printed size (ACL
layout: text width 6.3 in, column width 3.03 in) in a Times-like font. Tables
are bare LaTeX tabulars for \\input; captions are left to the authors.

  python -m scripts.paper_figures
  python -m scripts.paper_figures --latex /path/to/tectonic   # also PDF versions of the tables
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator

from scripts import plot_replay_compact
from scripts.plot_replay_by_steps import load as load_replay
from scripts.plot_styles import PRETRAIN_COLORS, pair_style

ENDPOINTS = Path("results/replicated_endpoint_evidence/derived")
ROUTER = Path("results/router_mechanism/replicated")
CLAIMS = Path("results/claim_statistics")
EXPERT_CHANGE = Path("results/expert_weight_change")
OUT = Path("reports/paper-figures")
TEXT_WIDTH, COLUMN_WIDTH = 6.3, 3.03
DATASETS = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
TARGETS = {"starcoderdata": 1.5, "wikitext103": .25}
STEPS = {"starcoderdata": (60, 240, 960, 1920, 3200), "wikitext103": (60, 240, 720, 1920, 3200)}
# Tokens in one pass over each fine-tuning set after best-fit packing (PRETRAINING_PROTOCOL.md).
TOKENS_PER_STEP, TOKENS_PER_EPOCH = 65536, {"starcoderdata": 216.2e6, "wikitext103": 49.0e6}
EXPERTS, BASES = (1, 4, 8, 16), (42, 43, 44)
OPTIMIZERS = {"adamw": "AdamW", "muon": "Muon"}
PAIRS = (("adamw", "adamw"), ("adamw", "muon"), ("muon", "adamw"), ("muon", "muon"))
ROUTER_METRICS = {"displacement": ("Displacement", 100, "pp"), "maxvio": ("MaxVio", 1, ""),
                  "load_tv": ("Load TV", 100, "pp")}
STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
         "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
         "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
         "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def expert_axis(ax, experts):
    ax.set_xscale("log", base=2)
    ax.set_xlim(experts[0] / 1.25, experts[-1] * 1.25)
    ax.set_xticks(experts, [str(e) for e in experts])
    ax.xaxis.set_minor_locator(NullLocator())


# ---------------------------------------------------------------------------
# Question 1

def tradeoff_series(rows):
    """(dataset, E, pair) -> five (learning, sd, forgetting, sd), shortest run first."""
    out = {}
    for d in DATASETS:
        for e in EXPERTS:
            for pair in PAIRS:
                g = {int(r["steps"]): r for r in rows
                     if (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"]) == (d, e, *pair)}
                if tuple(sorted(g)) != STEPS[d]:
                    raise ValueError(f"incomplete endpoint series: {d}, E={e}, {pair}")
                out[d, e, pair] = [tuple(float(g[t][k]) for k in ("mean_learning", "sd_learning",
                                                                  "mean_forgetting", "sd_forgetting"))
                                   for t in STEPS[d]]
    return out


def plot_tradeoff(series, out, name="q1_tradeoff", max_epochs=1):
    """Forgetting against learning; max_epochs=None keeps the multi-epoch WikiText runs."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.3), sharex="row", sharey="row", layout="constrained")
    shown = {d: sum(max_epochs is None or t * TOKENS_PER_STEP <= max_epochs * TOKENS_PER_EPOCH[d] for t in STEPS[d])
             for d in DATASETS}
    for (d, title), row in zip(DATASETS.items(), axes):
        for e, ax in zip(EXPERTS, row):
            for pair in PAIRS:
                style = pair_style(pair)
                x, xsd, y, ysd = zip(*series[d, e, pair][:shown[d]])
                ax.errorbar(x, y, xerr=xsd, yerr=ysd, fmt="none", ecolor=style["color"], elinewidth=.5, alpha=.55)
                ax.plot(x, y, lw=1, **style)
                ax.plot(x, y, "o", ms=3.2, mec=style["color"], mew=.8,
                        mfc=style["color"] if pair[0] == pair[1] else "white")
            ax.axvline(TARGETS[d], color=".35", ls=":", lw=.8, zorder=0)
            ax.grid(alpha=.2, lw=.4)
            if d == "starcoderdata":
                ax.set_title(f"$E = {e}$")
        row[0].set_ylabel(f"{title}\nForgetting (nats/token)")
    for ax in axes[1]:
        ax.set_xlabel("Learning (nats/token)")
    pairs = [Line2D([], [], marker="o", ms=3.2, lw=1, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                    label=rf"{OPTIMIZERS[p[0]]} $\rightarrow$ {OPTIMIZERS[p[1]]}", **pair_style(p)) for p in PAIRS]
    fig.legend(handles=pairs, loc="outside upper center", ncols=4, frameon=False)
    save(fig, out, name)


def plot_forgetting_by_sparsity(rows, out):
    """Headline figure: forgetting at matched learning against the number of experts, for the four optimizer pairs."""
    cells = {(r["dataset"], int(r["n_experts"]), (r["pretrain_optimizer"], r["ft_optimizer"])):
             (float(r["mean_forgetting"]), float(r["sd_forgetting"])) for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.45), layout="constrained")
    for (d, name), ax in zip(DATASETS.items(), axes):
        for i, pair in enumerate(PAIRS):
            value, sd = zip(*(cells[d, e, pair] for e in EXPERTS))
            style = pair_style(pair)
            ax.errorbar([e * 1.045 ** (i - 1.5) for e in EXPERTS], value, yerr=sd, marker="o", ms=4.2, lw=1.4,
                        elinewidth=.9, capsize=2, capthick=.9, mfc=style["color"] if pair[0] == pair[1] else "white", **style)
        expert_axis(ax, EXPERTS)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 5, 10)))
        ax.set_title(rf"{name} ($\ell_0 = {TARGETS[d]:.2f}$)")
        ax.set_xlabel("Experts per layer $E$")
        ax.grid(axis="y", alpha=.25, lw=.4)
    axes[0].set_ylabel("Forgetting at matched\nlearning $F$ (nats/token)")
    fig.legend(handles=[Line2D([], [], marker="o", ms=4.2, lw=1.4, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                               label=rf"{OPTIMIZERS[p[0]]} $\rightarrow$ {OPTIMIZERS[p[1]]}", **pair_style(p)) for p in PAIRS],
               loc="outside upper center", ncols=4, frameon=False)
    save(fig, out, "q1_forgetting_by_sparsity")


def plot_learning_by_steps(series, out):
    """Final learning against run length (log scale); runs beyond one epoch are shaded."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.4), sharex="row", sharey="row", layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        one_epoch, right = TOKENS_PER_EPOCH[d] / TOKENS_PER_STEP, STEPS[d][-1] * 1.3
        for e, ax in zip(EXPERTS, row):
            for pair in PAIRS:
                learning, sd, _, _ = zip(*series[d, e, pair])
                style = pair_style(pair)
                ax.errorbar(STEPS[d], learning, yerr=sd, marker="o", ms=3, lw=1, elinewidth=.7, capsize=1.2, capthick=.7,
                            mfc=style["color"] if pair[0] == pair[1] else "white", **style)
            if STEPS[d][-1] > one_epoch:
                ax.axvspan(one_epoch, right, color=".92", lw=0, zorder=0)
            ax.set_xscale("log")
            ax.set_xlim(STEPS[d][0] / 1.3, right)
            ax.set_xticks(STEPS[d], [f"{t:,}" for t in STEPS[d]], rotation=50, ha="right", rotation_mode="anchor",
                          fontsize=6.5)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", alpha=.25, lw=.4)
            if d == "starcoderdata":
                ax.set_title(f"$E = {e}$" + (" (dense)" if e == 1 else ""))
        row[0].set_ylabel(f"{name}\nLearning (nats/token)")
    for ax in axes[1]:
        ax.set_xlabel("Fine-tuning steps")
    fig.legend(handles=[Line2D([], [], marker="o", ms=3, lw=1, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                               label=rf"{OPTIMIZERS[p[0]]} $\rightarrow$ {OPTIMIZERS[p[1]]}", **pair_style(p)) for p in PAIRS],
               loc="outside upper center", ncols=4, frameon=False)
    save(fig, out, "appendix_learning_by_steps")


def mismatch_gaps(rows):
    """(dataset, pretraining optimizer, E) -> mismatched-minus-matched F of each pretrained base."""
    runs = {}
    for r in rows:
        key = (r["dataset"], r["pretrain_optimizer"], int(r["n_experts"]), int(r["base_seed"]))
        runs.setdefault(key, {})[int(r["ft_seed"])] = float(r["penalty"])
    out = {}
    for d in DATASETS:
        for pre in OPTIMIZERS:
            for e in EXPERTS:
                per_base = [runs[d, pre, e, b] for b in BASES]
                if any(sorted(v) != [1, 2, 3] for v in per_base):
                    raise ValueError(f"expected three fine-tuning seeds per base: {d}, {pre}, E={e}")
                out[d, pre, e] = [mean(v.values()) for v in per_base]
    return out


def plot_gaps(gaps, out):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.75), layout="constrained")
    for (d, name), ax in zip(DATASETS.items(), axes):
        for pre, shift in (("adamw", .94), ("muon", 1.06)):
            x = [e * shift for e in EXPERTS]
            values = [gaps[d, pre, e] for e in EXPERTS]
            color = PRETRAIN_COLORS[pre]
            for xi, v in zip(x, values):
                ax.plot([xi] * 3, v, "o", ms=2, color=color, alpha=.4, mew=0)
            ax.errorbar(x, [mean(v) for v in values], yerr=[stdev(v) for v in values], marker="o", ms=3.5, lw=1.1,
                        elinewidth=.8, capsize=1.5, capthick=.8, color=color)
        ax.axhline(0, color=".35", lw=.7)
        expert_axis(ax, EXPERTS)
        ax.set_title(name)
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 5, 10)))
        ax.grid(axis="y", alpha=.25, lw=.4)
    axes[0].set_ylabel(r"$\Delta F$ (nats/token)")
    fig.supxlabel("Experts per layer $E$", fontsize=8)
    fig.legend(handles=pretrain_handles(), loc="outside upper center", ncols=2, frameon=False, columnspacing=1.2)
    save(fig, out, "q1_mismatch_gap")


def pretrain_handles():
    return [Line2D([], [], marker="o", ms=3.5, lw=1.1, color=PRETRAIN_COLORS[p], label=f"{n}-pretrained")
            for p, n in OPTIMIZERS.items()]


def estimate(value, sd, digits, bold=False):
    """Text-mode digits (the paper's Times), with the SD in small type and without its leading zero."""
    text = f"{abs(value):.{digits}f}"
    text = rf"\textbf{{{text}}}" if bold else text
    sign = "$-$" if value < 0 else ""
    return rf"{sign}{text}{{\scriptsize\,$\pm${f'{sd:.{digits}f}'.lstrip('0')}}}"


def forgetting_table(rows):
    """E x pretraining optimizer (rows) by dataset x fine-tuning optimizer (columns)."""
    cells = {(r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"]):
             (float(r["mean_forgetting"]), float(r["sd_forgetting"])) for r in rows}
    if cells.keys() != {(d, e, *p) for d in DATASETS for e in EXPERTS for p in PAIRS}:
        raise ValueError("matched-learning cells are incomplete")

    def entry(key):
        best = min(cells[(*key[:3], ft)][0] for ft in OPTIMIZERS)
        return estimate(*cells[key], 3, bold=cells[key][0] == best)
    lines = [
        "% Minimum forgetting F (nats/token) at learning >= l0 (StarCoderData 1.50, WikiText-103 0.25).",
        "% Mean +- sample SD over three pretrained bases (each the mean of three fine-tuning seeds).",
        "% Bold = the fine-tuning optimizer with lower mean forgetting, per dataset, E and pretraining optimizer.",
        "% Needs booktabs and multirow. Generated by scripts/paper_figures.py; do not edit by hand.",
        r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{StarCoderData, $\Omega_1$} & \multicolumn{2}{c}{WikiText-103, $\Omega_1$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"$E$ & $\Omega_0$ & AdamW & Muon & AdamW & Muon \\"]
    for e in EXPERTS:
        lines.append(r"\midrule")
        for i, (pre, name) in enumerate(OPTIMIZERS.items()):
            first = rf"\multirow{{2}}{{*}}{{{e}}}" if i == 0 else ""
            values = " & ".join(entry((d, e, pre, ft)) for d in DATASETS for ft in OPTIMIZERS)
            lines.append(rf"{first} & {name} & {values} \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def plot_gap_by_target(rows, out):
    """Mismatch gap at every learning target that all one-epoch runs cover."""
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.1), sharex="row", sharey="row", layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        for e, ax in zip(EXPERTS, row):
            for pre in OPTIMIZERS:
                g = sorted((float(r["target"]), float(r["gap"]), float(r["sd"])) for r in rows
                           if (r["dataset"], r["pretrain_optimizer"], int(r["n_experts"])) == (d, pre, e))
                x, y, sd = map(list, zip(*g))
                ax.plot(x, y, lw=1.1, color=PRETRAIN_COLORS[pre])
                ax.fill_between(x, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)],
                                color=PRETRAIN_COLORS[pre], alpha=.18, lw=0)
            ax.axhline(0, color=".35", lw=.7)
            ax.axvline(TARGETS[d], color=".35", ls=":", lw=.8, zorder=0)
            ax.margins(x=0)
            ax.grid(axis="y", alpha=.25, lw=.4)
            if d == "starcoderdata":
                ax.set_title(f"$E = {e}$")
        row[0].set_ylabel(f"{name}\n$\\Delta F$ (nats/token)")
    for ax in axes[1]:
        ax.set_xlabel(r"Learning target $\ell_0$")
    fig.legend(handles=[Line2D([], [], lw=1.1, color=PRETRAIN_COLORS[p], label=f"{n}-pretrained")
                        for p, n in OPTIMIZERS.items()], loc="outside upper center", ncols=2, frameon=False)
    save(fig, out, "appendix_gap_by_target")


def p_value(p):
    if p >= .001:
        return f"{p:.3f}" if p < .0995 else f"{p:.2f}"
    mantissa, exponent = f"{p:.0e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def target_table(rows):
    """Number of bases with a positive gap, and its sign-test p-value, at selected learning targets."""
    lines = [
        "% Dependence of the mismatch effect on the learning target l0 (nats/token), runs within one epoch only.",
        "% Positive: pretrained bases (of 24) whose forgetting is higher with the mismatched optimizer.",
        "% p: exact two-sided sign test over the 24 bases, per dataset and target, uncorrected. Bold l0 = target used.",
        "% Needs booktabs. Generated by scripts/paper_figures.py; do not edit by hand.",
        r"\begin{tabular}{@{}lcc@{\hspace{1.5em}}lcc@{}}", r"\toprule",
        r"\multicolumn{3}{@{}c@{\hspace{1.5em}}}{StarCoderData} & \multicolumn{3}{c@{}}{WikiText-103} \\",
        r"\cmidrule(r{1.5em}){1-3}\cmidrule{4-6}", r"$\ell_0$ & Positive & $p$ & $\ell_0$ & Positive & $p$ \\", r"\midrule"]

    def column(d, digits):
        out = []
        for r in sorted((r for r in rows if r["dataset"] == d and r["in_table"] == "True"), key=lambda r: float(r["target"])):
            t = f"{float(r['target']):.{digits}f}"
            t = rf"\textbf{{{t}}}" if float(r["target"]) == TARGETS[d] else t
            out.append(f"{t} & {r['positive']}/{r['n']} & {p_value(float(r['p_two_sided']))}")
        return out
    left, right = column("starcoderdata", 2), column("wikitext103", 3)
    left += [" & & "] * (len(right) - len(left))
    return "\n".join([*lines, *(rf"{a} & {b} \\" for a, b in zip(left, right)), r"\bottomrule", r"\end{tabular}", ""])


# ---------------------------------------------------------------------------
# Question 2

def router_effects(rows):
    """(dataset, metric, pretraining optimizer, E) -> mean and SD of the paired difference, in plotted units."""
    out = {}
    for r in rows:
        if r["horizon"] == "matched_learning" and r["metric"] in ROUTER_METRICS and r["n_experts"] != "1":
            scale = ROUTER_METRICS[r["metric"]][1]
            out[r["dataset"], r["metric"], r["pretrain_optimizer"], int(r["n_experts"])] = (
                scale * float(r["mean"]), scale * float(r["sd"]))
    if len(out) != 2 * len(ROUTER_METRICS) * 2 * 3:
        raise ValueError("router contrasts are incomplete")
    return out


def plot_router_effects(effects, out):
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.0), sharex=True, sharey="col", layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        for (metric, (label, _, unit)), ax in zip(ROUTER_METRICS.items(), row):
            for pre, shift in (("adamw", .97), ("muon", 1.03)):
                v = [effects[d, metric, pre, e] for e in EXPERTS[1:]]
                ax.errorbar([e * shift for e in EXPERTS[1:]], [a for a, _ in v], yerr=[b for _, b in v], marker="o",
                            ms=3.5, lw=1.1, elinewidth=.8, capsize=1.5, capthick=.8, color=PRETRAIN_COLORS[pre])
            ax.axhline(0, color=".35", lw=.7)
            expert_axis(ax, EXPERTS[1:])
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=(1, 2, 5, 10)))
            ax.grid(axis="y", alpha=.25, lw=.4)
            if d == "starcoderdata":
                ax.set_title(rf"$\Delta$ {label}" + (f" ({unit})" if unit else ""))
        row[0].set_ylabel(f"{name}\nswitch $-$ match")
    fig.supxlabel("Experts per layer $E$", fontsize=8)
    fig.legend(handles=pretrain_handles(), loc="outside upper center", ncols=2, frameon=False)
    save(fig, out, "q2_router_effects")


def correlation_table(rows):
    cells = {(r["dataset"], r["comparison"], r["metric"]): (float(r["mean_rho"]), float(r["sd_rho"])) for r in rows}
    lines = [
        "% Spearman rank correlation rho between a router metric m and forgetting F at matched learning.",
        "% Left:  rho(m, F) across the 12 sparse settings (E x pretraining x fine-tuning optimizer).",
        "% Right: rho(Delta m, Delta F) across the 6 optimizer switches (E x pretraining optimizer), where Delta is",
        "%        mismatched minus matched from the same base model, for the metric AND for forgetting.",
        "% Each rho is computed within one pretraining seed; entries are mean +- sample SD over the three seeds.",
        "% Needs booktabs. Generated by scripts/paper_figures.py; do not edit by hand.",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Across settings} & \multicolumn{2}{c}{Effect of mismatch} \\",
        r" & \multicolumn{2}{c}{$\rho(m, F)$, $n = 12$} & \multicolumn{2}{c}{$\rho(\Delta m, \Delta F)$, $n = 6$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Router metric $m$ & StarCoder & WikiText & StarCoder & WikiText \\", r"\midrule"]
    for metric, (label, _, _) in ROUTER_METRICS.items():
        values = [estimate(*cells[d, comparison, metric], 2)
                  for comparison in ("absolute_F", "paired_delta_F") for d in DATASETS]
        lines.append(rf"{label} & {' & '.join(values)} \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


# ---------------------------------------------------------------------------
# Question 3

def plot_replay_by_sparsity(cells, out):
    """Share of forgetting recovered by replay for each E: median and range of the three bases."""
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.5), sharex="row", sharey=True, layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        for e, ax in zip(EXPERTS[1:], row):
            for i, pair in enumerate(PAIRS):
                v = [sorted(100 * cells[(d, e, *pair, b, t)]["chi1"] for b in BASES) for t in STEPS[d]]
                low, mid, high = zip(*v)
                style = pair_style(pair)
                ax.errorbar([x + (i - 1.5) * .11 for x in range(len(v))], mid,
                            yerr=([m - a for a, m in zip(low, mid)], [b - m for m, b in zip(mid, high)]), marker="o", ms=3,
                            lw=1, elinewidth=.7, mfc=style["color"] if pair[0] == pair[1] else "white", **style)
            ax.axhline(0, color=".35", lw=.7)
            ax.set_yscale("symlog", linthresh=20, linscale=1.5)
            ax.set_ylim(-150, 22)
            ax.set_yticks((-100, -40, -20, -10, 0, 10, 20), ("$-$100", "$-$40", "$-$20", "$-$10", "0", "10", "20"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(range(len(STEPS[d])), [f"{t:,}" for t in STEPS[d]])
            ax.grid(axis="y", alpha=.25, lw=.4)
            if d == "starcoderdata":
                ax.set_title(f"$E = {e}$")
        row[0].set_ylabel(f"{name}\n$\\chi_1$ (%)")
    for ax in axes[1]:
        ax.set_xlabel("Fine-tuning steps")
    fig.legend(handles=[Line2D([], [], marker="o", ms=3, lw=1, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                               label=rf"{OPTIMIZERS[p[0]]} $\rightarrow$ {OPTIMIZERS[p[1]]}", **pair_style(p)) for p in PAIRS],
               loc="outside upper center", ncols=4, frameon=False)
    save(fig, out, "appendix_replay_by_sparsity")


def plot_expert_change(rows, out):
    """Relative weight change of the experts at the end of each run; bars span the least- to most-changed expert."""
    cells = {(r["dataset"], int(r["n_experts"]), (r["pretrain_optimizer"], r["ft_optimizer"]), int(r["steps"])): r
             for r in rows}
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 3.4), sharex="row", sharey="row", layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        beyond = sum(t * TOKENS_PER_STEP <= TOKENS_PER_EPOCH[d] for t in STEPS[d])
        for e, ax in zip(EXPERTS, row):
            for i, pair in enumerate(PAIRS):
                mid, low, high = ([100 * float(cells[d, e, pair, t][m + "_change_mean"]) for t in STEPS[d]]
                                  for m in ("mean", "least", "most"))
                style = pair_style(pair)
                ax.errorbar([x + (i - 1.5) * .12 for x in range(len(mid))], mid,
                            yerr=([m - a for m, a in zip(mid, low)], [b - m for m, b in zip(mid, high)]), marker="o", ms=3,
                            lw=1, elinewidth=1, mfc=style["color"] if pair[0] == pair[1] else "white", **style)
            if beyond < len(STEPS[d]):
                ax.axvspan(beyond - .5, len(STEPS[d]) - .5, color=".92", lw=0, zorder=0)
            ax.set_xlim(-.5, len(STEPS[d]) - .5)
            ax.set_xticks(range(len(STEPS[d])), [f"{t:,}" for t in STEPS[d]], rotation=40, ha="right",
                          rotation_mode="anchor")
            ax.grid(axis="y", alpha=.25, lw=.4)
            if d == "starcoderdata":
                ax.set_title(f"$E = {e}$" + (" (dense)" if e == 1 else ""))
        top = max(100 * float(r["most_change_mean"]) for k, r in cells.items() if k[0] == d)
        row[0].set_ylim(0, 1.06 * top)
        row[0].set_ylabel(f"{name}\nWeight change (%)")
    for ax in axes[1]:
        ax.set_xlabel("Fine-tuning steps")
    fig.legend(handles=[Line2D([], [], marker="o", ms=3, lw=1, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                               label=rf"{OPTIMIZERS[p[0]]} $\rightarrow$ {OPTIMIZERS[p[1]]}", **pair_style(p)) for p in PAIRS],
               loc="outside upper center", ncols=4, frameon=False)
    save(fig, out, "appendix_expert_change")


def expert_change_table(rows):
    """Relative weight change at the end of fine-tuning, within one epoch."""
    cells = {(r["dataset"], int(r["steps"]), int(r["n_experts"])): r for r in rows}
    lines = [
        "% Relative weight change of an expert, rho = ||W - W_base||_F / ||W_base||_F, at the end of fine-tuning.",
        "% Dense: the feed-forward layers of the E = 1 model. MoE: mean over the experts of E = 4, 8, 16.",
        "% Least/most: change of the least- and most-changed expert of a layer, relative to that layer's mean.",
        "% Averages over layers, optimizer pairs, three pretrained bases and three fine-tuning seeds.",
        "% Needs booktabs and multirow. Generated by scripts/paper_figures.py; do not edit by hand.",
        r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
        r" & & \multicolumn{2}{c}{Weight change} & \multicolumn{2}{c}{Expert / layer mean} \\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", r"Dataset & Steps & Dense & MoE & Least & Most \\"]
    for d, name in DATASETS.items():
        lengths = [t for t in STEPS[d] if t * TOKENS_PER_STEP <= TOKENS_PER_EPOCH[d]]
        lines.append(r"\midrule")
        for i, t in enumerate(lengths):
            def sparse(column):
                return mean(float(cells[d, t, e][column]) for e in EXPERTS[1:])
            first = rf"\multirow{{{len(lengths)}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(rf"{first} & {t:,} & {100 * float(cells[d, t, 1]['mean_change_mean']):.0f}\% & "
                         rf"{100 * sparse('mean_change_mean'):.0f}\% & {sparse('min_over_mean_mean'):.2f} & "
                         rf"{sparse('max_over_mean_mean'):.2f} \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


# ---------------------------------------------------------------------------

def compile_table(latex, tex, pdf):
    """Typeset one tabular alone, at the paper's font and size."""
    document = "\n".join([
        r"\documentclass[border=4pt]{standalone}", r"\usepackage{times}", r"\usepackage[T1]{fontenc}",
        r"\usepackage{amsmath,booktabs,multirow}", r"\begin{document}", r"\footnotesize\setlength{\tabcolsep}{3pt}",
        tex, r"\end{document}"])
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "table.tex"
        source.write_text(document)
        subprocess.run([str(latex), str(source)], check=True, capture_output=True, cwd=tmp)
        pdf.write_bytes((Path(tmp) / "table.pdf").read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--latex", type=Path, help="tectonic or pdflatex, to typeset the tables as PDFs")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        series = tradeoff_series(read(ENDPOINTS / "endpoint_summary.csv"))
        plot_tradeoff(series, a.out)
        plot_tradeoff(series, a.out, name="appendix_tradeoff_all_lengths", max_epochs=None)
        plot_learning_by_steps(series, a.out)
        plot_forgetting_by_sparsity(read(ENDPOINTS / "matched_cells.csv"), a.out)
        plot_gaps(mismatch_gaps(read(ENDPOINTS / "matched_per_seed.csv")), a.out)
        plot_gap_by_target(read(CLAIMS / "target_sensitivity_by_setting.csv"), a.out)
        plot_router_effects(router_effects(read(ROUTER / "horizon-diagnostics/paired_contrasts.csv")), a.out)
        replay = load_replay(read(ROUTER / "horizon-diagnostics/horizon_base_means.csv"))
        plot_replay_by_sparsity(replay, a.out)
        plot_expert_change(read(EXPERT_CHANGE / "summary_by_pair.csv"), a.out)
        plot_replay_compact.plot(
            plot_replay_compact.pair_shares(replay),
            plot_replay_compact.outcome_counts(read(ROUTER / "documents-model/document_replay_trajectory.csv")),
            a.out, name="q3_replay", figsize=(TEXT_WIDTH, 3.6))
    tables = {"q1_forgetting_table": forgetting_table(read(ENDPOINTS / "matched_cells.csv")),
              "q2_router_correlation_table": correlation_table(
                  read(ROUTER / "horizon-diagnostics/matched_forgetting_correlations.csv")),
              "appendix_target_table": target_table(read(CLAIMS / "target_sensitivity.csv")),
              "appendix_expert_change_table": expert_change_table(read(EXPERT_CHANGE / "summary.csv"))}
    for name, tex in tables.items():
        (a.out / f"{name}.tex").write_text(tex)
        if a.latex:
            compile_table(a.latex.resolve(), tex, a.out / f"{name}.pdf")


if __name__ == "__main__":
    main()
