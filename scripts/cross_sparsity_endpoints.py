"""Analyze the verified cross-sparsity endpoint export using saved data only.

Run after scripts.export_finetune_sparsity:
    python -m scripts.cross_sparsity_endpoints results/cross_sparsity
"""

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from scripts.export_finetune_sparsity import EXPERTS, e_comparisons
from scripts.plot_styles import pair_style
from scripts.matched_learning import (
    DATASETS, NAMES, PAIRS, analyze, select_minimum, sensitivity_grid, support, write_csv,
)


COLORS = ("#0072B2", "#E69F00", "#CC79A7", "#009E73")
LABELS = {pair: " → ".join(NAMES[optimizer] for optimizer in pair) for pair in PAIRS}
REFERENCE_TARGETS = {"starcoderdata": (1.40, 1.55), "wikitext103": (0.20, 0.30)}


def load_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def equality_minimum(points, target):
    """Minimize over actual vertices or interpolations with exactly L = target."""
    candidates = [p.forgetting for p in points if p.learning == target]
    for left, right in itertools.pairwise(points):
        lo, hi = sorted((left.learning, right.learning))
        if lo < target < hi:
            weight = (target - left.learning) / (right.learning - left.learning)
            candidates.append((1 - weight) * left.forgetting + weight * right.forgetting)
    return min(candidates)


def estimator_checks(comparison, E, target):
    rows = []
    for curve in comparison.curves:
        selected = select_minimum(curve.points, target)
        vertex = min((p for p in curve.points if p.learning >= target),
                     key=lambda p: (p.forgetting, p.axis))
        exact = equality_minimum(curve.points, target)
        if not math.isclose(selected.forgetting, min(vertex.forgetting, exact), rel_tol=0, abs_tol=1e-12):
            raise ValueError("paper minimum must include exact crossings and eligible vertices")
        rows.append(dict(dataset=comparison.cohort.dataset, n_experts=E, pretrain_optimizer=curve.pretrain,
                         ft_optimizer=curve.ft, base_seed=curve.base_seed, ft_seed=curve.ft_seed,
                         target_learning=target, minimum_forgetting=selected.forgetting,
                         achieved_learning=selected.learning, kind=selected.kind, equality_forgetting=exact,
                         measured_only_forgetting=vertex.forgetting, measured_only_learning=vertex.learning,
                         measured_only_horizon=vertex.horizon))
    return rows


def fit_slopes(checks):
    by_cell = defaultdict(list)
    for row in checks:
        cell = (row["dataset"], row["pretrain_optimizer"], row["ft_optimizer"], row["n_experts"])
        by_cell[cell].append(row["minimum_forgetting"])
    rows = []
    for dataset, (pre, ft) in itertools.product(DATASETS, PAIRS):
        for experts in ((1, 4, 8, 16), (4, 8, 16)):
            x = np.log2(experts)
            y = np.array([mean(by_cell[dataset, pre, ft, E]) for E in experts])
            a, b = np.polynomial.polynomial.polyfit(x, y, 1)
            tss = float(np.sum((y - y.mean())**2))
            r_squared = 1 - float(np.sum((y - a - b*x)**2)) / tss if tss else None
            rows.append(dict(dataset=dataset, pretrain_optimizer=pre, ft_optimizer=ft,
                             expert_counts=",".join(map(str, experts)), intercept=float(a),
                             slope_per_doubling=float(b), r_squared=r_squared))
    return rows


def summarize(checks):
    groups = defaultdict(list)
    for row in checks:
        groups[tuple(row[name] for name in ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer"))].append(row)
    out = []
    for (dataset, E, pre, ft), rows in sorted(groups.items()):
        if {r["ft_seed"] for r in rows} != {1, 2, 3} or len(rows) != 3:
            raise ValueError("expected three distinct fine-tuning seeds per cell")
        out.append(dict(dataset=dataset, n_experts=E, pretrain_optimizer=pre, ft_optimizer=ft,
                        target_learning=rows[0]["target_learning"],
                        mean_forgetting=mean(r["minimum_forgetting"] for r in rows),
                        sd_forgetting=stdev(r["minimum_forgetting"] for r in rows),
                        mean_achieved_learning=mean(r["achieved_learning"] for r in rows),
                        n_above_target=sum(r["achieved_learning"] > r["target_learning"] for r in rows),
                        equality_mean_forgetting=mean(r["equality_forgetting"] for r in rows),
                        measured_only_mean_forgetting=mean(r["measured_only_forgetting"] for r in rows)))
    return out




def plot_primary(cells, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), layout="constrained")
    experts = sorted(EXPERTS)
    offsets = (-.18, -.06, .06, .18)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        for pair, offset in zip(PAIRS, offsets, strict=True):
            rows = [r for r in cells if r["dataset"] == dataset and
                    (r["pretrain_optimizer"], r["ft_optimizer"]) == pair]
            ax.errorbar(np.log2(experts) + offset, [r["mean_forgetting"] for r in rows],
                        yerr=[r["sd_forgetting"] for r in rows], marker="o", capsize=3, **pair_style(pair),
                        label=LABELS[pair], lw=1.5)
        ax.set(title=f"{DATASETS[dataset]} · ℓ₀ = {rows[0]['target_learning']:.2f}",
               xlabel="Experts per layer", ylabel="Minimum forgetting (nats/token)")
        ax.set_xticks(np.log2(experts), labels=experts)
        ax.grid(axis="y", alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, fontsize=9)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_sensitivity(sweep, targets, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7), layout="constrained")
    for col, dataset in enumerate(DATASETS):
        for row, pre in enumerate(NAMES):
            ax = axes[row, col]
            for E, color in zip(sorted(EXPERTS), COLORS, strict=True):
                values = [r for r in sweep if r["n_experts"] == E and r["dataset"] == dataset
                          and r["pretrain_optimizer"] == pre]
                ax.plot([r["target_learning"] for r in values], [r["penalty_mean"] for r in values],
                        label=f"E={E}", color=color, lw=1.8)
            ax.axhline(0, color="0.35", lw=.9)
            ax.axvline(targets[dataset], color="0.35", ls=":", lw=1.1)
            ax.grid(axis="y", alpha=.22)
            ax.set(title=f"{DATASETS[dataset]} · {NAMES[pre]} base", xlabel="Learning threshold (nats/token)",
                   ylabel="Switched − matched F (nats/token)")
    axes[0, 0].legend(ncols=2, fontsize=9)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_endpoint_curves(comparisons, targets, path):
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7), sharex="row", sharey="row", layout="constrained")
    for row, dataset in enumerate(DATASETS):
        for col, E in enumerate(sorted(EXPERTS)):
            ax = axes[row, col]
            comparison = next(c for c in comparisons[E] if c.estimand == "endpoint" and c.cohort.dataset == dataset)
            for pair in PAIRS:
                curves = [c for c in comparison.curves if (c.pretrain, c.ft) == pair]
                points = list(zip(*(c.points for c in curves), strict=True))
                x = [mean(p.learning for p in ps) for ps in points]
                y = [mean(p.forgetting for p in ps) for ps in points]
                x_sd = [stdev(p.learning for p in ps) for ps in points]
                y_sd = [stdev(p.forgetting for p in ps) for ps in points]
                ax.errorbar(x, y, xerr=x_sd, yerr=y_sd, capsize=2, **pair_style(pair),
                            lw=1.4, label=LABELS[pair], zorder=2)
                for marker, a, b in zip(("o", "s", "D"), x, y, strict=True):
                    ax.scatter(a, b, color=pair_style(pair)["color"], marker=marker, s=22, zorder=3)
            ax.axvline(targets[dataset], color="0.4", ls=":", lw=1)
            ax.grid(alpha=.18)
            ax.set_title(f"E={E}")
            ax.set_xlabel("Learning (nats/token)")
            if col == 0:
                ax.set_ylabel(f"{DATASETS[dataset]}\nForgetting (nats/token)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    root = parser.parse_args().export
    targets = json.loads((root / "metadata.json").read_text())["explicit_targets"]["endpoint"]
    all_comparisons = e_comparisons(load_rows(root / "selected_endpoints.csv"),
                                    load_rows(root / "selected_trajectories.csv"))
    if set(all_comparisons) != EXPERTS:
        raise ValueError("requires finalized exports for E=1/4/8/16")
    checks, sweep = [], []
    for dataset, target in targets.items():
        comps = {E: next(c for c in cs if c.estimand == "endpoint" and c.cohort.dataset == dataset)
                 for E, cs in all_comparisons.items()}
        limits = [support(c) for c in comps.values()]
        lo, hi = max(a for a, _ in limits), min(b for _, b in limits)
        if not lo < target < hi:
            raise ValueError(f"primary target outside interior of common support for {dataset}")
        grid = sensitivity_grid(lo, hi, 301, target, *REFERENCE_TARGETS[dataset])
        for E, comparison in comps.items():
            checks.extend(estimator_checks(comparison, E, target))
            for x in grid:
                summaries, _, _ = analyze(comparison, x)
                sweep.extend(dict(n_experts=E, **r) for r in summaries)

    saved = {(r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
              int(r["ft_seed"])): float(r["forgetting"])
             for r in load_rows(root / "matched_selections.csv")}
    current = {(r["dataset"], r["n_experts"], r["pretrain_optimizer"], r["ft_optimizer"],
                r["ft_seed"]): r["minimum_forgetting"] for r in checks}
    if saved.keys() != current.keys() or any(not math.isclose(saved[k], v, rel_tol=0, abs_tol=1e-12)
                                            for k, v in current.items()):
        raise ValueError("primary matched-learning results disagree with verified export")
    cells = summarize(checks)
    write_csv(root / "matched_cells.csv", cells)
    write_csv(root / "estimator_checks.csv", checks)
    write_csv(root / "threshold_sensitivity.csv", sweep)
    write_csv(root / "log2_scaling.csv", fit_slopes(checks))
    plot_primary(cells, root / "forgetting_by_sparsity.png")
    plot_sensitivity(sweep, targets, root / "threshold_sensitivity.png")
    plot_endpoint_curves(all_comparisons, targets, root / "endpoint_curves.png")


if __name__ == "__main__":
    main()
