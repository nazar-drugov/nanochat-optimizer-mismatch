"""Publication-readable final-endpoint figures from the audited 2026-11-30 export.

All comparisons use independently decayed final endpoints at the selected
per-horizon LR; no within-run points. Cross-E comparisons are conditional on
pretraining seed 42, with sample SD over its three FT seeds. E8 replication is
separate: sample SD across three pretraining-seed means (three FT seeds each).
Run: python -m scripts.plot_endpoint_evidence results/endpoint_evidence_20261130
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.plot_finetune_endpoints import DATASETS, PAIRS, NAMES, MAIN_LENGTHS, _place_labels
from scripts.plot_styles import pair_style

EXPERTS = (1, 4, 8, 16)
COLORS = dict(zip(EXPERTS, ("#0072B2", "#D55E00", "#009E73", "#AA4499")))

PAIR_COLORS = {pair: pair_style(pair)["color"] for pair in PAIRS}
EXPERT_MARKERS = dict(zip(EXPERTS, ("o", "s", "D", "^")))
LONG_LENGTHS = {d: (*h, 1920, 3200) for d, h in MAIN_LENGTHS.items()}
TARGETS = {"starcoderdata": 1.50, "wikitext103": .25}
METRICS = ("learning", "forgetting", "loss_d0", "loss_d1")


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return (row["dataset"], int(row["n_experts"]), row["pretrain_optimizer"],
            row["ft_optimizer"], int(row["steps"]))


def pair_label(pair):
    return " → ".join(NAMES[o] for o in pair)


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-9)


def validate_inputs(raw, summary, matched):
    """Verify cohort coverage and independent-seed summaries before plotting."""
    groups = defaultdict(dict)
    for row in raw:
        k = key(row)
        d, e, pre, ft, h = k
        seed = int(row["base_seed"]), int(row["ft_seed"])
        if (d not in DATASETS or e not in EXPERTS or (pre, ft) not in PAIRS or h not in LONG_LENGTHS[d] or
                seed[0] not in (42, 43, 44) or seed[1] not in (1, 2, 3) or (e != 8 and seed[0] != 42)):
            raise ValueError(f"unexpected endpoint key: {k, seed}")
        if seed in groups[k]:
            raise ValueError(f"duplicate endpoint {k, seed}")
        if not all(math.isfinite(float(row[m])) for m in (*METRICS, "lr")) or float(row["lr"]) <= 0:
            raise ValueError(f"invalid endpoint numbers: {k, seed}")
        groups[k][seed] = row
    expected = {}
    for k, rows in groups.items():
        d, e, *_, h = k
        seeds42 = {(42, s) for s in (1, 2, 3)}
        allseeds = {(b, s) for b in (42, 43, 44) for s in (1, 2, 3)}
        replicated = e == 8 and h in (LONG_LENGTHS[d] if d == "starcoderdata" else MAIN_LENGTHS[d])
        if set(rows) != (allseeds if replicated else seeds42):
            raise ValueError(f"unexpected/missing FT or base seeds: {k}")
        if not all(close(row["lr"], rows[(42, 1)]["lr"]) for row in rows.values()):
            raise ValueError(f"mixed selected learning rates: {k}")
        expected["seed42", k] = [rows[(42, s)] for s in (1, 2, 3)]
        if replicated:
            expected["e8_three_bases", k] = list(rows.values())
    index = {}
    for row in summary:
        group = row["cohort"], key(row)
        if group in index or group not in expected:
            raise ValueError(f"duplicate or unrecognized summary group: {group}")
        rows = expected[group]
        n_bases = len({int(r["base_seed"]) for r in rows})
        if (int(row["n_base_seeds"]) != n_bases or int(row["n_ft_seeds"]) != 3 or
                int(row["n_runs"]) != len(rows) or not close(row["lr"], rows[0]["lr"])):
            raise ValueError(f"summary replication/LR mismatch: {group}")
        for m in METRICS:
            values = [float(r[m]) for r in rows] if n_bases == 1 else [
                mean(float(r[m]) for r in rows if int(r["base_seed"]) == b) for b in (42, 43, 44)]
            if not close(row[f"mean_{m}"], mean(values)) or not close(row[f"sd_{m}"], stdev(values)):
                raise ValueError(f"summary mean/SD mismatch: {group}, {m}")
        index[group] = row
    if set(index) != set(expected):
        raise ValueError("summary omitted selected endpoint groups")
    for d in DATASETS:
        for e in EXPERTS:
            horizon_sets = [{h for (cohort, (dataset, E, p, f, h)) in index
                             if cohort == "seed42" and (dataset, E, p, f) == (d, e, pre, ft)}
                            for pre, ft in PAIRS]
            if any(s != horizon_sets[0] for s in horizon_sets) or not set(MAIN_LENGTHS[d]) <= horizon_sets[0]:
                raise ValueError(f"incomplete pair/horizon coverage: {d}, E={e}")
    for d in DATASETS:
        for pair in PAIRS:
            h = {k[-1] for c, k in index if c == "e8_three_bases" and k[:4] == (d, 8, *pair)}
            if h != set(LONG_LENGTHS[d] if d == "starcoderdata" else MAIN_LENGTHS[d]):
                raise ValueError(f"incorrect E8 replication coverage: {d}, {pair}")
    common = {}
    for row in matched:
        if row["cohort"] != "common_seed42":
            continue
        k = (row["dataset"], int(row["n_experts"]), row["pretrain_optimizer"], row["ft_optimizer"])
        if (k in common or k[0] not in DATASETS or k[1] not in EXPERTS or k[2:] not in PAIRS or
                int(row["n_base_seeds"]) != 1 or int(row["n_ft_seeds"]) != 3 or int(row["n_runs"]) != 3 or
                not close(row["target_learning"], TARGETS[k[0]]) or
                not all(math.isfinite(float(row[x])) for x in ("mean_forgetting", "sd_forgetting")) or
                float(row["sd_forgetting"]) < 0):
            raise ValueError(f"invalid common matched-learning row: {k}")
        common[k] = row
    if len(common) != len(DATASETS)*len(EXPERTS)*len(PAIRS):
        raise ValueError("common matched-learning cohort incomplete")
    return index, common


def series(index, cohort, dataset, e, pair):
    return sorted((r for (c, k), r in index.items() if c == cohort and k[:4] == (dataset, e, *pair)),
                  key=lambda r: int(r["steps"]))


def values(rows, metric):
    return [float(r[f"mean_{metric}"]) for r in rows], [float(r[f"sd_{metric}"]) for r in rows]


def coverage_counts(index, datasets=DATASETS):
    """Only advertise horizon counts actually present in the displayed cohort."""
    return sorted({len(series(index, "seed42", d, e, pair))
                   for d in datasets for e in EXPERTS for pair in PAIRS})


def legend_experts(fig, *, coverage):
    handles = [Line2D([], [], marker=marker, color="0.35", ls="none", label=f"E = {e}")
               for e, marker in EXPERT_MARKERS.items()]
    handles += [Line2D([], [], color="0.35", marker="o", ls="none",
                       markerfacecolor="0.35" if n == 5 else "white", label=f"{n} horizons")
                for n in coverage]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=10)


def endpoint_series(ax, rows, color, ls, label_index=0, *, marker="o", filled=True):
    x, xe = values(rows, "learning")
    y, ye = values(rows, "forgetting")
    ax.errorbar(x, y, xerr=xe, yerr=ye, marker=marker, markerfacecolor=color if filled else "white",
                markersize=4, lw=1.55, elinewidth=.9,
                capsize=2.2, color=color, ls=ls, alpha=.95, zorder=3)
    offsets = ((-4, 6), (5, 6), (-4, -6), (5, -6))
    dx, dy = offsets[label_index % len(offsets)]
    for r, a, b in zip(rows, x, y):
        ax.annotate(f"{int(r['steps']):,}", (a, b), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, color=color, ha="left" if dx > 0 else "right",
                    va="bottom" if dy > 0 else "top", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.78, pad=.25))


def style(ax):
    ax.grid(alpha=.20, lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)


def add_displaced_label_leaders(ax, renderer):
    """Tie crowded, displaced horizon labels to their own endpoint marker."""
    threshold = 8 * ax.figure.dpi / 72  # points, measured to nearest text edge
    for annotation in ax.texts:
        if not isinstance(annotation, matplotlib.text.Annotation):
            continue
        marker = ax.transData.transform(annotation.xy)
        box = annotation.get_window_extent(renderer)
        edge = np.clip(marker, (box.x0, box.y0), (box.x1, box.y1))
        distance = np.linalg.norm(edge - marker)
        if distance <= threshold:
            continue
        # Leave a small gap at the marker and label, without changing axis
        # limits or including the leader in the earlier collision optimizer.
        direction = (edge - marker) / distance
        gap = 2 * ax.figure.dpi / 72
        start, finish = ax.transData.inverted().transform(
            [marker + gap * direction, edge - gap * direction])
        ax.plot([start[0], finish[0]], [start[1], finish[1]],
                color=annotation.get_color(), lw=.55, alpha=.65, zorder=4,
                scalex=False, scaley=False, clip_on=False)


def save(fig, out, name, *, labels=False):
    if labels:
        fig.canvas.draw()
        for ax in fig.axes:
            _place_labels(ax, fig.canvas.get_renderer())
        # Keep layout fixed after measuring the annotations.
        fig.set_layout_engine("none")
        fig.canvas.draw()
        for ax in fig.axes:
            add_displaced_label_leaders(ax, fig.canvas.get_renderer())
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_tradeoff_panel(ax, index, dataset, pair, ylabel):
    for k, e in enumerate(EXPERTS):
        rows = series(index, "seed42", dataset, e, pair)
        appearance = pair_style(pair)
        endpoint_series(ax, rows, appearance["color"], appearance["ls"], k,
                        marker=EXPERT_MARKERS[e], filled=len(rows)==5)
    ax.axvline(TARGETS[dataset], color=".4", ls=":", lw=.9, zorder=1)
    ax.set_title(pair_label(pair), fontsize=11, fontweight="semibold")
    ax.set_xlabel("Learning (nats/token)")
    ax.set_ylabel(ylabel)
    ax.margins(.13)
    style(ax)


def plot_cross_e(index, out):
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), sharex="row", sharey="row", layout="constrained")
    for i, d in enumerate(DATASETS):
        for j, pair in enumerate(PAIRS):
            draw_tradeoff_panel(axes[i, j], index, d, pair,
                                f"{DATASETS[d]}\nForgetting (nats/token)" if j == 0 else "")
    fig.suptitle("Final learning–forgetting endpoints by number of experts\nPretraining seed 42 · error bars: ±1 SD across three fine-tuning seeds",
                 fontsize=15, fontweight="semibold")
    legend_experts(fig, coverage=coverage_counts(index))
    save(fig, out, "cross_e_learning_forgetting", labels=True)
    for d in DATASETS:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.9), sharex=True, sharey=True, layout="constrained")
        for i, pair in enumerate(PAIRS):
            draw_tradeoff_panel(axes.flat[i], index, d, pair, "Forgetting (nats/token)" if i % 2 == 0 else "")
            axes.flat[i].tick_params(labelbottom=True)
        fig.suptitle(f"{DATASETS[d]} · final learning–forgetting endpoints\nPretraining seed 42 · ±1 SD across three fine-tuning seeds",
                     fontsize=15, fontweight="semibold")
        legend_experts(fig, coverage=coverage_counts(index, (d,)))
        save(fig, out, f"cross_e_learning_forgetting_{d}", labels=True)


def draw_horizon_panel(ax, index, dataset, pair, metric, title, ylabel):
    for e in EXPERTS:
        rows = series(index, "seed42", dataset, e, pair)
        y, ye = values(rows, metric)
        ax.errorbar([np.log2(int(r["steps"])) for r in rows], y, yerr=ye, marker=EXPERT_MARKERS[e],
                    markerfacecolor=PAIR_COLORS[pair] if len(rows)==5 else "white",
                    markersize=4, lw=1.55, capsize=2.2, **pair_style(pair))
    ax.set_title(title, fontsize=11, fontweight="semibold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.log2(LONG_LENGTHS[dataset]), [f"{h:,}" for h in LONG_LENGTHS[dataset]], rotation=25)
    ax.set_xlabel("Fine-tuning steps (log₂ scale)")
    ax.tick_params(labelbottom=True)
    style(ax)


def plot_horizons(index, out):
    fig, axes = plt.subplots(4, 4, figsize=(15.2, 12.4), sharex="row", sharey="row", layout="constrained")
    for i, d in enumerate(DATASETS):
        for m_ix, metric in enumerate(("learning", "forgetting")):
            row_idx = i*2 + m_ix
            for j, pair in enumerate(PAIRS):
                draw_horizon_panel(axes[row_idx, j], index, d, pair, metric,
                                   pair_label(pair) if row_idx == 0 else "",
                                   f"{DATASETS[d]}\n{metric.capitalize()} (nats/token)" if j == 0 else "")
    fig.suptitle("Final learning and forgetting versus training horizon\nPretraining seed 42 · ±1 SD across three fine-tuning seeds",
                 fontsize=15, fontweight="semibold")
    legend_experts(fig, coverage=coverage_counts(index))
    save(fig, out, "cross_e_endpoint_length_trends")
    for d in DATASETS:
        fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.5), sharex="row", sharey="row", layout="constrained")
        for i, metric in enumerate(("learning", "forgetting")):
            for j, pair in enumerate(PAIRS):
                draw_horizon_panel(axes[i, j], index, d, pair, metric, pair_label(pair) if i == 0 else "",
                                   f"{metric.capitalize()} (nats/token)" if j == 0 else "")
        fig.suptitle(f"{DATASETS[d]} · final learning and forgetting versus horizon\nPretraining seed 42 · ±1 SD across three fine-tuning seeds",
                     fontsize=14, fontweight="semibold")
        legend_experts(fig, coverage=coverage_counts(index, (d,)))
        save(fig, out, f"cross_e_endpoint_length_trends_{d}")


def same_three_and_five_minima(selections):
    """Check per-seed forgetting, not merely equality of aggregate means."""
    groups = {c: {} for c in ("common_seed42", "all_available_seed42")}
    for row in selections:
        cohort = row["cohort"]
        if cohort not in groups:
            continue
        k = (row["dataset"], int(row["n_experts"]), row["pretrain_optimizer"],
             row["ft_optimizer"], int(row["base_seed"]), int(row["ft_seed"]))
        if k in groups[cohort]:
            raise ValueError(f"duplicate matched selection: {cohort}, {k}")
        groups[cohort][k] = float(row["forgetting"])
    expected = {(d, e, pre, ft, 42, s) for d in DATASETS for e in EXPERTS
                for pre, ft in PAIRS for s in (1, 2, 3)}
    a, b = groups.values()
    if set(a) != expected or set(b) != expected:
        raise ValueError("missing paired seed-42 selections for three/five-horizon comparison")
    return all(close(a[k], b[k]) for k in expected)


def plot_matched(common, out, *, identical_all_five=False):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
    offsets = (-.15, -.05, .05, .15)
    for d, ax in zip(DATASETS, axes):
        for pair, offset in zip(PAIRS, offsets):
            rows = [common[(d, e, *pair)] for e in EXPERTS]
            y, ye = values(rows, "forgetting")
            ax.errorbar(np.log2(EXPERTS) + offset, y, yerr=ye, marker="o", lw=1.6,
                        capsize=3, markersize=5, **pair_style(pair), label=pair_label(pair))
        ax.set(title=f"{DATASETS[d]} · ℓ₀ = {TARGETS[d]:.2f}", xlabel="Experts per layer (log₂ scale)",
               ylabel="Minimum forgetting at L ≥ ℓ₀ (nats/token)")
        ax.set_xticks(np.log2(EXPERTS), [str(e) for e in EXPERTS])
        style(ax)
    horizon_note = ("Common three-horizon minima equal all-five-horizon minima\nSeed 42 · ±1 SD across three paired FT seeds"
                    if identical_all_five else "Common three horizons · seed 42 · ±1 SD across three paired FT seeds")
    fig.suptitle(f"Matched-learning forgetting across sparsity\n{horizon_note}",
                 fontsize=14, fontweight="semibold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    save(fig, out, "common_horizons_matched_learning_scaling")


def plot_replicated_e8(index, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), layout="constrained")
    for d, ax in zip(DATASETS, axes):
        for k, pair in enumerate(PAIRS):
            rows = series(index, "e8_three_bases", d, 8, pair)
            endpoint_series(ax, rows, PAIR_COLORS[pair], pair_style(pair)["ls"], k)
        ax.set(title=f"{DATASETS[d]} · {len(rows)} horizons", xlabel="Learning (nats/token)",
               ylabel="Forgetting (nats/token)")
        ax.margins(.15)
        style(ax)
    fig.suptitle("E = 8 independently replicated endpoint comparison\nThree pretraining seeds × three FT seeds · ±1 SD across pretraining-seed means",
                 fontsize=14, fontweight="semibold")
    fig.legend(handles=[Line2D([], [], **pair_style(p), marker="o", lw=1.5, label=pair_label(p)) for p in PAIRS],
               loc="outside lower center", ncols=4, frameon=False)
    save(fig, out, "e8_replicated_learning_forgetting", labels=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    index, common = validate_inputs(*(read_csv(args.root / filename) for filename in
                                      ("selected_endpoints.csv", "endpoint_summary.csv", "matched_cells.csv")))
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "figure.facecolor": "white", "pdf.fonttype": 42})
    plot_cross_e(index, out)
    plot_horizons(index, out)
    identical_all_five = (coverage_counts(index) == [5] and
                          same_three_and_five_minima(read_csv(args.root / "matched_selections.csv")))
    plot_matched(common, out, identical_all_five=identical_all_five)
    plot_replicated_e8(index, out)


if __name__ == "__main__":
    main()
