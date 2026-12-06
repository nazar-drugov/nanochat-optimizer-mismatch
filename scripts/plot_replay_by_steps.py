"""Route replay on real run endpoints, at each fixed run length.

Counterpart of the matched-learning replay figures without interpolation: every
value is measured on a fine-tuned model at the end of its run. For each
pretrained base, R (loss recovered by forcing the base routes) and F
(forgetting) are averaged over three fine-tuning seeds, and the share is
chi1 = R/F. Mismatched and matched runs of one panel have the same length and
checkpoints, but separately selected learning rates and unequal learning.

Run: python -m scripts.plot_replay_by_steps
"""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from scripts.plot_styles import PRETRAIN_COLORS

ROOT = Path("results/router_mechanism/replicated")
STEPS = {"starcoderdata": (60, 240, 960, 1920, 3200), "wikitext103": (60, 240, 720, 1920, 3200)}
NAMES = {"starcoderdata": "StarCoderData (Python)", "wikitext103": "WikiText-103"}
EXPERTS, BASES = (4, 8, 16), (42, 43, 44)
PAIRS = (("adamw", "adamw"), ("adamw", "muon"), ("muon", "adamw"), ("muon", "muon"))
LETTER = {"adamw": "A", "muon": "M"}
MARKERS = dict(zip(BASES, "os^"))


def load(rows):
    """(dataset, E, pretrain, finetune, base, steps) -> F, R, learning, chi1, for the sparse models."""
    out = {}
    for r in rows:
        if int(r["n_experts"]) == 1:
            continue
        key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
               int(r["base_seed"]), int(r["horizon"]))
        if key in out:
            raise ValueError(f"duplicate base mean: {key}")
        f, route = float(r["forgetting"]), float(r["F_route"])
        if f <= 0:
            raise ValueError(f"forgetting is not positive, so the share is undefined: {key}")
        out[key] = dict(F=f, R=route, learning=float(r["learning"]), chi1=route / f)
    expected = {(d, e, *p, b, t) for d in STEPS for e in EXPERTS for p in PAIRS for b in BASES for t in STEPS[d]}
    if out.keys() != expected:
        raise ValueError("base means do not cover every sparse model and run length")
    return out


def summary(cells):
    """Per dataset and run length: the share, and its change under mismatch by pretraining optimizer."""
    out = []
    for d, lengths in STEPS.items():
        for t in lengths:
            group = [v for k, v in cells.items() if k[0] == d and k[-1] == t]
            row = dict(dataset=d, steps=t, n=len(group), median_R=median(v["R"] for v in group),
                       median_chi1=median(v["chi1"] for v in group), min_chi1=min(v["chi1"] for v in group),
                       max_chi1=max(v["chi1"] for v in group), positive_R=sum(v["R"] > 0 for v in group))
            for pre in ("adamw", "muon"):
                ft = "muon" if pre == "adamw" else "adamw"
                diff = [cells[d, e, pre, ft, b, t]["chi1"] - cells[d, e, pre, pre, b, t]["chi1"]
                        for e in EXPERTS for b in BASES]
                row.update({f"{pre}_switch_n": len(diff), f"{pre}_switch_median_chi1": median(diff),
                            f"{pre}_switch_mean_chi1": mean(diff),
                            f"{pre}_switch_positive": sum(x > 0 for x in diff)})
            out.append(row)
    return out


def plot(cells, dataset, metric, out):
    share = metric == "chi1"
    scale, linear = (100, 20) if share else (1, .05 if dataset == "starcoderdata" else .02)
    fig, axes = plt.subplots(3, 5, figsize=(16, 9), sharey=True, layout="constrained")
    for e, row in zip(EXPERTS, axes):
        for t, ax in zip(STEPS[dataset], row):
            for x, pair in enumerate(PAIRS):
                color, matched = PRETRAIN_COLORS[pair[0]], pair[0] == pair[1]
                values = [cells[(dataset, e, *pair, b, t)] for b in BASES]
                for dx, b, v in zip((-.2, 0, .2), BASES, values):
                    ax.scatter(x + dx, scale * v[metric], marker=MARKERS[b], s=34, edgecolors=color,
                               facecolors=color if matched else "none", linewidths=1.3, zorder=3)
                center = mean(v["R"] for v in values)
                if share:
                    center /= mean(v["F"] for v in values)
                ax.hlines(scale * center, x - .34, x + .34, color=color, lw=1.8, ls="-" if matched else "--")
            ax.axhline(0, color=".45", lw=1)
            ax.set_yscale("symlog", linthresh=linear, linscale=1.5)
            ticks = ([-100, -50, -20, -10, 0, 10, 20, 50] if share else
                     [-1, -.2, -.05, 0, .05, .2] if dataset == "starcoderdata" else [-.1, -.02, -.01, 0, .01, .02, .05])
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(range(4), [f"{LETTER[p]}→{LETTER[q]}" for p, q in PAIRS])
            ax.set_xlim(-.55, 3.55)
            ax.set_title(f"E = {e} · {t:,} steps", fontsize=10.5)
            ax.grid(alpha=.2, lw=.7)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel("χ₁ = R/F (%)" if share else "R (nats/token)")
    what = "share of forgetting recovered by route replay" if share else "loss recovered by route replay"
    fig.suptitle(f"{NAMES[dataset]} · {what}, at fixed run length\n"
                 f"Real run endpoints, no interpolation · y-axis is linear within ±{linear:g}"
                 f"{'%' if share else ''} and logarithmic beyond", fontweight="semibold")
    handles = [Line2D([], [], marker=m, ls="none", color=".3", label=f"PT seed {b}") for b, m in MARKERS.items()]
    handles += [Line2D([], [], marker="o", ls="none", color=PRETRAIN_COLORS[p], label=f"{n}-pretrained")
                for p, n in (("adamw", "AdamW (A)"), ("muon", "Muon (M)"))]
    handles += [Line2D([], [], marker="o", ls="-", color=".3", label="matched"),
                Line2D([], [], marker="o", ls="--", color=".3", markerfacecolor="none", label="mismatched"),
                Line2D([], [], color=".3", lw=1.8, label="ratio of means" if share else "mean of three bases")]
    fig.legend(handles=handles, loc="outside lower center", ncols=8, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{'chi1' if share else 'recovered_loss'}_fixed_steps_{dataset}.{suffix}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-means", type=Path, default=ROOT / "horizon-diagnostics/horizon_base_means.csv")
    p.add_argument("--out", type=Path, default=ROOT / "replay-by-steps")
    a = p.parse_args()
    with open(a.base_means, newline="") as f:
        cells = load(csv.DictReader(f))
    a.out.mkdir(parents=True, exist_ok=True)
    rows = summary(cells)
    with open(a.out / "replay_by_steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for dataset in STEPS:
        for metric in ("chi1", "R"):
            plot(cells, dataset, metric, a.out)


if __name__ == "__main__":
    main()
