"""Router metrics versus forgetting, with the three pretraining seeds pooled.

The report's main table correlates across conditions separately within each
pretraining seed (12 sparse conditions for F, 6 switches for delta F) and then
averages the three correlations. This version ranks all three seeds together:
36 points for F, 18 for delta F, per dataset. Every point is still the mean of
three fine-tuning seeds. Both use the saved matched-learning values; nothing is
re-selected. The pooled points are not 36 independent experiments (the two
fine-tuning optimizers share a base model), so no p-value is reported.

Run: python -m scripts.pooled_router_forgetting
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.plot_styles import PRETRAIN_COLORS
from scripts.router_mechanism_model import correlation, ranks

ROOT = Path("results/router_mechanism/replicated")
RUN_KEY = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed")
DATASETS = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
EXPERTS, OPTIMIZERS, BASES, FT_SEEDS = (4, 8, 16), ("adamw", "muon"), (42, 43, 44), (1, 2, 3)
# metric: (source table, column, label), in the order of the report table
METRICS = {
    "displacement": ("horizon", "displacement", "Base displacement"),
    "adjacent_mean": ("horizon", "adjacent_mean", "Mean adjacent disagreement"),
    "adjacent_per_step": ("horizon", "adjacent_per_step", "Time-normalized adjacent disagreement"),
    "maxvio": ("horizon", "maxvio", "MaxVio"),
    "load_tv": ("horizon", "load_tv", "Marginal load TV"),
    "churn": ("router", "d0_churn", "Churn"),
    "multilayer": ("expert", "base_multilayer_fraction", "Tokens displaced ≥2 layers"),
    "retention": ("expert", "expert_macro_retention", "Macro expert retention"),
    "ft_load_cv": ("expert", "ft_expert_load_cv", "Cumulative training-load CV"),
    "expert_movement": ("expert", "expert_update_base_weighted", "Expert movement, base-weighted"),
}
SOURCES = {
    "horizon": "horizon-diagnostics/run_matched_learning_metrics.csv",
    "router": "matched-router/verified_matched_router_minima.csv",
    "expert": "token-expert/matched_token_expert_runs.csv",
}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def join_runs(tables):
    """One record per sparse run, requiring the same runs and the same F in every source."""
    indexed = {}
    for name, rows in tables.items():
        index = {}
        for r in rows:
            if int(r["n_experts"]) == 1:
                continue
            key = tuple(int(r[k]) if k in ("n_experts", "base_seed", "ft_seed") else r[k] for k in RUN_KEY)
            if key in index:
                raise ValueError(f"duplicate run in {name}: {key}")
            index[key] = r
        indexed[name] = index
    expected = {(d, e, p, q, b, s) for d in DATASETS for e in EXPERTS for p in OPTIMIZERS
                for q in OPTIMIZERS for b in BASES for s in FT_SEEDS}
    runs = {}
    for name, index in indexed.items():
        if index.keys() != expected:
            raise ValueError(f"{name} does not cover the sparse matched-learning grid")
    for key in sorted(expected):
        f = [float(index[key]["forgetting"]) for index in indexed.values()]
        if max(f) - min(f) > 1e-9:
            raise ValueError(f"forgetting differs between sources: {key}")
        runs[key] = {"forgetting": f[0], **{m: float(indexed[src][key][col])
                                            for m, (src, col, _) in METRICS.items()}}
    return runs


def condition_points(runs):
    """Average the three fine-tuning seeds: (dataset, E, pre, ft, base) -> values."""
    grouped = defaultdict(list)
    for key, values in runs.items():
        grouped[key[:-1]].append(values)
    return {k: {m: mean(v[m] for v in g) for m in g[0]} for k, g in grouped.items()}


def switch_points(points):
    """Mismatched minus matched from the same base model: (dataset, E, pre, base) -> values."""
    out = {}
    for (d, e, pre, ft, b), switched in points.items():
        if ft != pre:
            matched = points[d, e, pre, pre, b]
            out[d, e, pre, b] = {m: switched[m] - matched[m] for m in switched}
    return out


def spearman(rows, metric):
    return float(correlation(ranks([r[metric] for r in rows]), ranks([r["forgetting"] for r in rows])))


def correlations(points):
    """Per-seed (as in the main table) and pooled correlations from the same points."""
    out = []
    for comparison, source in (("absolute_F", points), ("paired_delta_F", switch_points(points))):
        for d in DATASETS:
            group = {k: v for k, v in source.items() if k[0] == d}
            for m, (_, _, label) in METRICS.items():
                per_seed = [spearman([v for k, v in group.items() if k[-1] == b], m) for b in BASES]
                out.append(dict(dataset=d, comparison=comparison, metric=m, label=label,
                                n_pooled=len(group), rho_pooled=spearman(list(group.values()), m),
                                n_per_seed=len(group) // len(BASES), rho_seed_mean=mean(per_seed),
                                rho_seed_sd=stdev(per_seed),
                                **{f"rho_seed_{b}": v for b, v in zip(BASES, per_seed)}))
    return out


def plot(points, table, out):
    """Every pooled point: forgetting (36) and the mismatch gap (18) against displacement and MaxVio."""
    rho = {(r["dataset"], r["comparison"], r["metric"]): r for r in table}
    switches = switch_points(points)
    markers = {4: "o", 8: "s", 16: "^"}
    columns = [("absolute_F", "displacement", "Base displacement (fraction)", "Forgetting F (nats/token)"),
               ("absolute_F", "maxvio", "MaxVio", "Forgetting F (nats/token)"),
               ("paired_delta_F", "displacement", "Δ displacement, mismatched − matched", "ΔF (nats/token)"),
               ("paired_delta_F", "maxvio", "Δ MaxVio, mismatched − matched", "ΔF (nats/token)")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    for (d, name), row in zip(DATASETS.items(), axes):
        for ax, (comparison, m, xlabel, ylabel) in zip(row, columns):
            delta = comparison == "paired_delta_F"
            for key, v in (switches if delta else points).items():
                if key[0] != d:
                    continue
                color = PRETRAIN_COLORS[key[2]]
                filled = not delta and key[3] == key[2]
                ax.scatter(v[m], v["forgetting"], marker=markers[key[1]], s=42, edgecolors=color,
                           facecolors=color if filled else "none", linewidths=1.4, alpha=.85)
            if delta:
                ax.axhline(0, color=".6", lw=.8)
                ax.axvline(0, color=".6", lw=.8)
            r = rho[d, comparison, m]
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.set_title(f"{name}\npooled ρ = {r['rho_pooled']:.2f} (n = {r['n_pooled']})", fontsize=11)
            ax.grid(alpha=.2, lw=.7)
            ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="none", color=PRETRAIN_COLORS[p], label=f"{n}-pretrained")
               for p, n in (("adamw", "AdamW"), ("muon", "Muon"))]
    handles += [Line2D([], [], marker="o", ls="none", color=".3", label="matched"),
                Line2D([], [], marker="o", ls="none", color=".3", markerfacecolor="none",
                       label="mismatched (or mismatched − matched)")]
    handles += [Line2D([], [], marker=mk, ls="none", color=".3", markerfacecolor="none", label=f"E = {e}")
                for e, mk in markers.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"pooled_router_forgetting.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "pooled-correlations")
    a = p.parse_args()
    points = condition_points(join_runs({k: read(a.root / v) for k, v in SOURCES.items()}))
    table = correlations(points)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "pooled_router_forgetting.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    plot(points, table, a.out)


if __name__ == "__main__":
    main()
