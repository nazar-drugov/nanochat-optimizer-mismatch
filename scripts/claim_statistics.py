"""Significance tests and effect sizes behind the paper's claims, from saved results only.

Every value is first averaged over the three fine-tuning seeds of one pretrained
base. "Gap" is mismatched minus matched at the matched-learning target.

* sign_tests.csv: pooled exact sign tests. The separately pretrained bases are the
  independent units; datasets share bases, so they are never combined.
* percentage_gaps.csv: mean gap as a share of mean matched forgetting.
* correlation_tests.csv: permutation p-values for the seed-averaged Spearman
  correlations, shuffling conditions jointly across pretraining seeds.
* target_sensitivity.csv, target_sensitivity_by_setting.csv: the forgetting gap and its sign test at every
  learning target l0 that all runs within one epoch cover.
* absolute_frontier.csv: lowest D0 loss at a given D1 loss, for each optimizer pair.

These tests were chosen after seeing the results and are not corrected for
multiple comparisons.

Run: python -m scripts.claim_statistics
"""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.router_mechanism_model import exact_sign_test, ranks

HORIZONS = Path("results/router_mechanism/replicated/horizon-diagnostics")
ENDPOINTS = Path("results/replicated_endpoint_evidence/derived/selected_endpoints.csv")
OUT = Path("results/claim_statistics")
DATASETS, OPTIMIZERS = ("starcoderdata", "wikitext103"), ("adamw", "muon")
EXPERTS, SPARSE, BASES, FT_SEEDS = (1, 4, 8, 16), (4, 8, 16), (42, 43, 44), (1, 2, 3)
PAIRS = tuple(itertools.product(OPTIMIZERS, repeat=2))
METRICS = ("displacement", "maxvio", "load_tv")
ONE_EPOCH = {"starcoderdata": 3200, "wikitext103": 720}  # longest run within one pass over the data
OTHER = {"adamw": "muon", "muon": "adamw"}
TARGET = {"starcoderdata": 1.5, "wikitext103": .25}  # the paper's learning targets
TABLE_TARGETS = {"starcoderdata": (1.42, 1.5, 1.55, 1.6, 1.65, 1.7),
                 "wikitext103": (.175, .2, .225, .25, .275, .3, .32)}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def matched_values(rows):
    """(dataset, E, pretrain, finetune, base) -> metrics and forgetting at the matched-learning target."""
    out = {}
    for r in rows:
        key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"], int(r["base_seed"]))
        if key in out:
            raise ValueError(f"duplicate base: {key}")
        out[key] = {m: float(r[m]) for m in (*METRICS, "forgetting")}
    if out.keys() != set(itertools.product(DATASETS, EXPERTS, OPTIMIZERS, OPTIMIZERS, BASES)):
        raise ValueError("matched-learning base means are incomplete")
    return out


def gap(values, d, e, pre, b, metric="forgetting"):
    return values[d, e, pre, OTHER[pre], b][metric] - values[d, e, pre, pre, b][metric]


def sign_tests(values):
    out = []

    def add(claim, d, scope, gaps):
        positive, negative = sum(g > 0 for g in gaps), sum(g < 0 for g in gaps)
        out.append(dict(claim=claim, dataset=d, scope=scope, positive=positive, n=len(gaps),
                        p_two_sided=exact_sign_test(positive, negative)))
    for d in DATASETS:
        for scope, bases in (("all bases", BASES), ("without seed 42", BASES[1:])):
            add("forgetting", d, scope, [gap(values, d, e, pre, b) for e in EXPERTS for pre in OPTIMIZERS for b in bases])
        for metric in METRICS:
            for pre in OPTIMIZERS:
                add(metric, d, f"{pre} to {OTHER[pre]}", [gap(values, d, e, pre, b, metric) for e in SPARSE for b in BASES])
    return out


def percentage_gaps(values):
    out = []
    for d, pre, e in itertools.product(DATASETS, OPTIMIZERS, EXPERTS):
        matched = [values[d, e, pre, pre, b]["forgetting"] for b in BASES]
        gaps = [gap(values, d, e, pre, b) for b in BASES]
        shares = [100 * g / m for g, m in zip(gaps, matched)]
        out.append(dict(dataset=d, pretrain_optimizer=pre, n_experts=e, gap=mean(gaps), matched=mean(matched),
                        percent=100 * mean(gaps) / mean(matched), min_base=min(shares), max_base=max(shares)))
    return out


def mean_spearman(x, y):
    """Average over seeds (rows) of the correlation between rank arrays."""
    x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    return float(((x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))).mean())


def permutation_p(x, y, draws=20000, seed=0):
    """Two-sided p for the seed-averaged Spearman correlation; x and y are (seeds, conditions).

    One shuffle of the conditions is applied to all seeds, which keeps the dependence between seeds.
    All permutations are used up to seven conditions, otherwise random ones plus the observed order.
    """
    x, y = np.array([ranks(r) for r in x]), np.array([ranks(r) for r in y])
    observed, n = mean_spearman(x, y), x.shape[1]
    if n <= 7:
        null = [mean_spearman(x, y[:, list(p)]) for p in itertools.permutations(range(n))]
    else:
        rng = np.random.default_rng(seed)
        null = [observed, *(mean_spearman(x, y[:, rng.permutation(n)]) for _ in range(draws))]
    return observed, float(np.mean(np.abs(null) >= abs(observed) - 1e-12))


def correlation_tests(values, draws=20000):
    out = []
    settings = tuple(itertools.product(SPARSE, OPTIMIZERS, OPTIMIZERS))
    switches = tuple(itertools.product(SPARSE, OPTIMIZERS))
    for d, metric in itertools.product(DATASETS, METRICS):
        def level(m):
            return [[values[(d, *s, b)][m] for s in settings] for b in BASES]

        def change(m):
            return [[gap(values, d, e, pre, b, m) for e, pre in switches] for b in BASES]
        for comparison, f, n in (("rho(m, F)", level, len(settings)), ("rho(dm, dF)", change, len(switches))):
            rho, p = permutation_p(f(metric), f("forgetting"), draws)
            out.append(dict(dataset=d, metric=metric, comparison=comparison, n=n, rho=rho, p_permutation=p))
    return out


def lowest_d0(curve, target):
    """Lowest D0 loss with D1 loss <= target on the polyline through run lengths, as for matched learning."""
    points = sorted(curve)
    found = [d0 for _, d1, d0 in points if d1 <= target]
    for (_, a, y), (_, b, z) in zip(points, points[1:]):
        if (a - target) * (b - target) < 0:
            found.append(y + (target - a) / (b - a) * (z - y))
    return min(found)


def target_sensitivity(rows, grid=101):
    """Gap in F against the learning target; returns (pooled sign tests, per-setting gaps)."""
    curves = defaultdict(list)
    for r in rows:
        if int(r["steps"]) <= ONE_EPOCH[r["dataset"]]:
            key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
                   int(r["base_seed"]), int(r["ft_seed"]))
            # Negated learning turns "learning >= l0" into the "<= target" form of lowest_d0.
            curves[key].append((int(r["steps"]), -float(r["learning"]), float(r["forgetting"])))
    pooled, settings = [], []
    for d in DATASETS:
        learning = [[-x for _, x, _ in c] for k, c in curves.items() if k[0] == d]
        lo, hi = max(map(min, learning)), min(map(max, learning))
        if not all(lo <= t <= hi for t in (TARGET[d], *TABLE_TARGETS[d])):
            raise ValueError(f"a reported target is outside the common learning range of {d}")
        for target in sorted({*np.linspace(lo, hi, grid).tolist(), *TABLE_TARGETS[d]}):
            everything = []
            for pre, e in itertools.product(OPTIMIZERS, EXPERTS):
                gaps = [mean(lowest_d0(curves[d, e, pre, OTHER[pre], b, s], -target)
                             - lowest_d0(curves[d, e, pre, pre, b, s], -target) for s in FT_SEEDS) for b in BASES]
                everything += gaps
                settings.append(dict(dataset=d, target=target, pretrain_optimizer=pre, n_experts=e, gap=mean(gaps),
                                     sd=stdev(gaps), positive=sum(g > 0 for g in gaps)))
            up, down = sum(g > 0 for g in everything), sum(g < 0 for g in everything)
            pooled.append(dict(dataset=d, target=target, in_table=target in TABLE_TARGETS[d], positive=up,
                               n=len(everything), p_two_sided=exact_sign_test(up, down)))
    return pooled, settings


def absolute_frontier(rows, one_epoch, n_targets=5):
    curves = defaultdict(list)
    for r in rows:
        if not one_epoch or int(r["steps"]) <= ONE_EPOCH[r["dataset"]]:
            key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
                   int(r["base_seed"]), int(r["ft_seed"]))
            curves[key].append((int(r["steps"]), float(r["loss_d1"]), float(r["loss_d0"])))
    out = []
    for d in DATASETS:
        losses = [[d1 for _, d1, _ in c] for k, c in curves.items() if k[0] == d]
        easiest, hardest = min(map(max, losses)), max(map(min, losses))
        for e, target in itertools.product(EXPERTS, np.linspace(easiest, hardest, n_targets)):
            d0 = {p: mean(lowest_d0(curves[(d, e, *p, b, s)], target) for b in BASES for s in FT_SEEDS) for p in PAIRS}
            best = min(d0, key=d0.get)
            out.append(dict(runs="one epoch" if one_epoch else "all lengths", dataset=d, n_experts=e,
                            d1_loss_target=float(target), best=" to ".join(best),
                            **{f"d0_loss_{p}_to_{q}": v for (p, q), v in d0.items()}))
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    values = matched_values(read(HORIZONS / "matched_learning_base_means.csv"))
    endpoints = read(ENDPOINTS)
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "sign_tests.csv", sign_tests(values))
    write(a.out / "percentage_gaps.csv", percentage_gaps(values))
    write(a.out / "correlation_tests.csv", correlation_tests(values))
    pooled, settings = target_sensitivity(endpoints)
    write(a.out / "target_sensitivity.csv", pooled)
    write(a.out / "target_sensitivity_by_setting.csv", settings)
    write(a.out / "absolute_frontier.csv", [*absolute_frontier(endpoints, False), *absolute_frontier(endpoints, True)])


if __name__ == "__main__":
    main()
