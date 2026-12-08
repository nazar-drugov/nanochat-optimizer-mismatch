"""One paper-sized figure summarizing route replay at fixed run length.

Top: share of forgetting recovered (chi1 = R/F) for each optimizer pair, as the
median and interquartile range over nine sparse cells (E = 4, 8, 16 x three
pretrained bases, each averaged over three fine-tuning seeds). Medians are used
because single bases reach shares below -100%. Bottom: how many of all 36 cells
replay helps or harms, judged by each cell's 95% document-bootstrap interval.

Run: python -m scripts.plot_replay_compact
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.plot_replay_by_steps import BASES, EXPERTS, PAIRS, ROOT, STEPS, load
from scripts.plot_styles import pair_style

TITLES = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
OPTIMIZER = {"adamw": "AdamW", "muon": "Muon"}
OUTCOMES = {"helps": "#44AA99", "insignificant": "#DDDDDD", "harms": "#882255"}  # not the optimizer colors


def pair_shares(cells):
    """(dataset, pair, steps) -> (first quartile, median, third quartile) of chi1 in percent."""
    out = {}
    for d, lengths in STEPS.items():
        for pair in PAIRS:
            for t in lengths:
                v = [100 * cells[(d, e, *pair, b, t)]["chi1"] for e in EXPERTS for b in BASES]
                out[d, pair, t] = tuple(np.percentile(v, (25, 50, 75)))
    return out


def outcome_counts(rows):
    """(dataset, steps) -> Counter of cells where replay helps, harms, or has no significant effect."""
    out, seen = {(d, t): Counter() for d in STEPS for t in STEPS[d]}, set()
    for r in rows:
        if r["comparison"] != "cell" or r["steps"] != r["checkpoint_step"] or int(r["n_experts"]) == 1:
            continue
        key = tuple(r[k] for k in ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "base_seed", "steps"))
        if key in seen:
            raise ValueError(f"duplicate cell: {key}")
        seen.add(key)
        lo, hi = float(r["R_lo"]), float(r["R_hi"])
        out[r["dataset"], int(r["steps"])]["helps" if lo > 0 else "harms" if hi < 0 else "insignificant"] += 1
    if any(sum(c.values()) != 36 for c in out.values()):
        raise ValueError("expected 36 sparse cells per dataset and run length")
    return out


def plot(shares, counts, out, name="replay_compact", figsize=(6.8, 3.9)):
    plt.rcParams.update({"pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex="col", sharey="row", layout="constrained",
                             gridspec_kw={"height_ratios": (1.75, 1)})
    for (d, title), top, bottom in zip(TITLES.items(), *axes):
        x = np.arange(len(STEPS[d]))
        for i, pair in enumerate(PAIRS):
            q1, mid, q3 = np.array([shares[d, pair, t] for t in STEPS[d]]).T
            matched = pair[0] == pair[1]
            style = pair_style(pair)
            top.errorbar(x + (i - 1.5) * .11, mid, yerr=(mid - q1, q3 - mid), marker="o", ms=4, lw=1.4,
                         elinewidth=.9, mfc=style["color"] if matched else "white", **style)
        top.axhline(0, color=".4", lw=.8)
        top.set_title(title, fontsize=9.5)
        base = np.zeros(len(x))
        for outcome, color in OUTCOMES.items():
            n = np.array([counts[d, t][outcome] for t in STEPS[d]])
            bottom.bar(x, n, .62, bottom=base, color=color)
            for xi, b, k in zip(x, base, n):
                if k >= 4:
                    bottom.text(xi, b + k / 2, k, ha="center", va="center", fontsize=7.5,
                                color="white" if outcome == "harms" else "black")
            base += n
        bottom.set(xticks=x, xticklabels=[f"{t:,}" for t in STEPS[d]], yticks=(0, 18, 36), ylim=(0, 36))
        bottom.set_xlabel("Fine-tuning steps", fontsize=8.5)
        for ax in (top, bottom):
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
        top.grid(axis="y", alpha=.25, lw=.6)
    axes[0, 0].set_ylabel("Forgetting recovered\nby replay, $\\chi_1$ (%)", fontsize=8.5)
    axes[1, 0].set_ylabel("Settings (of 36)", fontsize=8.5)
    handles = [Line2D([], [], marker="o", ms=4, lw=1.4, mfc=pair_style(p)["color"] if p[0] == p[1] else "white",
                      label=f"{OPTIMIZER[p[0]]} → {OPTIMIZER[p[1]]}", **pair_style(p)) for p in PAIRS]
    handles += [Patch(color=c, label=o if o == "insignificant" else f"replay {o}") for o, c in OUTCOMES.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "replay-by-steps")
    a = p.parse_args()
    with open(a.root / "horizon-diagnostics/horizon_base_means.csv", newline="") as f:
        shares = pair_shares(load(csv.DictReader(f)))
    with open(a.root / "documents-model/document_replay_trajectory.csv", newline="") as f:
        counts = outcome_counts(csv.DictReader(f))
    a.out.mkdir(parents=True, exist_ok=True)
    plot(shares, counts, a.out)


if __name__ == "__main__":
    main()
