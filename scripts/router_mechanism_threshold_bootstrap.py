"""Conditional D0/D1 document uncertainty for the common-horizon endpoint minimum."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from scripts.router_mechanism_model import read_csv, verify_pair, write_csv


HORIZONS = {"starcoderdata": (60, 240, 960), "wikitext103": (60, 240, 720)}
FULL_HORIZONS = {d:(*h,1920,3200) for d,h in HORIZONS.items()}
TARGETS = {"starcoderdata": (1.35, 1.40, 1.50, 1.55, 1.58),
           "wikitext103": (.18, .20, .25, .30, .32)}
PRIMARY = {"starcoderdata": 1.50, "wikitext103": .25}
DESIGN = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed")
METRICS = ("F", "R", "W")
FIELDS = {"F": "forgetting", "R": "F_route", "W": "F_fixed", "L": "learning"}


def group(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in fields)].append(row)
    return grouped


def candidates(learning, total_f, horizons, target):
    """Select minimum F subject to L>=target, within observed learning support."""
    learning, total_f = np.asarray(learning), np.asarray(total_f)
    if learning.shape != total_f.shape or learning.ndim != 2 or learning.shape[1] != len(horizons):
        raise ValueError("Threshold polyline shape mismatch")
    if not np.isfinite(learning).all() or not np.isfinite(total_f).all():
        raise ValueError("Threshold polyline has nonfinite measurements")
    n = len(learning)
    best_left = np.zeros(n, dtype=int)
    best_right = np.zeros(n, dtype=int)
    supported = ((learning.min(axis=1) <= target) & (learning.max(axis=1) >= target))
    best_forgetting = np.full(n, np.inf)
    best_horizon = np.full(n, np.inf)
    best_weight = np.zeros(n)

    def update(left, right, weight, eligible):
        f = (1 - weight)*total_f[:, left] + weight*total_f[:, right]
        at = (1 - weight)*horizons[left] + weight*horizons[right]
        replace = eligible & ((f < best_forgetting) | ((f == best_forgetting) & (at < best_horizon)))
        best_left[replace], best_right[replace] = left, right
        best_weight[replace] = weight[replace]
        best_forgetting[replace] = f[replace]
        best_horizon[replace] = at[replace]

    for index in range(len(horizons)):
        update(index, index, np.zeros(n), learning[:, index] >= target)
    for index in range(len(horizons)-1):
        lo, hi = learning[:, index], learning[:, index+1]
        eligible = (np.minimum(lo, hi) < target) & (target < np.maximum(lo, hi))
        weight = np.divide(target-lo, hi-lo, out=np.zeros(n), where=eligible)
        update(index, index+1, weight, eligible)
    return best_left, best_right, best_weight, supported


def evaluate(values, selection):
    """Apply the same choices to every outcome, preserving F=R+W per draw."""
    left, right, weight, supported = selection
    index = np.arange(values.shape[0])
    result = (1-weight)*values[index, left] + weight*values[index, right]
    return np.where(supported, result, np.nan)


def repeat_choice(selection, n):
    return tuple(np.repeat(value, n) for value in selection)


def endpoints(rows, horizons=HORIZONS):
    common = [row for row in rows if row["steps"] == row["checkpoint_step"]
              and int(row["steps"]) in horizons[row["dataset"]]]
    for key, trajectory in group(common, DESIGN).items():
        ordered = sorted(trajectory, key=lambda row: int(row["steps"]))
        if tuple(int(row["steps"]) for row in ordered) != horizons[key[0]]:
            raise ValueError(f"Incomplete endpoint curve for {key}")
        yield key, ordered


def resample(n, rng, reps):
    return rng.multinomial(n, np.full(n, 1/n), size=reps).astype(float)


def resample_archive(path, rows, fields, rng, reps):
    """One independent document axis, drawn in sync for all of its endpoints."""
    with np.load(path, allow_pickle=False) as archive:
        order = {key:i for i,key in enumerate(archive["state_ids"].astype(str))}
        counts = archive["doc_counts"]
        keep = counts > 0
        weights = counts[keep]
        source = [order[row["state_id"]] for row in rows]
        draws = resample(len(weights), rng, reps)
        totals = draws @ weights
        samples = {}
        for field in fields:
            data = archive[field][source][:, keep]
            if not np.isfinite(data).all():
                raise ValueError(f"{path}: nonfinite scored document {field}")
            weighted = data * weights
            observed = weighted.sum(axis=1) / weights.sum()
            scalars = [float(row[FIELDS[field]]) for row in rows]
            if not np.allclose(observed, scalars, rtol=0, atol=5e-6):
                raise ValueError(f"{path}: weighted endpoint {field} differs from checked logs")
            samples[field] = np.vstack((observed, (draws @ weighted.T)/totals[:, None]))
    return samples, int(keep.sum())


def threshold_samples(points, values, target, horizon_map=HORIZONS):
    horizons = horizon_map[points[0]["dataset"]]
    truth = candidates(values["L"][:1], values["F"][:1], horizons, target)
    if not truth[3][0]:
        return []
    draws = len(values["L"]) - 1
    l_fixed = np.broadcast_to(values["L"][0], (draws, len(horizons)))
    modes = {
        "fixed_selection": repeat_choice(truth, draws),
        "fixed_learning_reselect_F": candidates(l_fixed, values["F"][1:], horizons, target),
        "joint_reselect_LF": candidates(values["L"][1:], values["F"][1:], horizons, target),
    }
    observed = {metric: evaluate(values[metric][:1], truth)[0] for metric in (*METRICS, "L")}
    return [
        dict(mode=mode, target=target, truth_left=horizons[int(truth[0][0])],
             truth_right=horizons[int(truth[1][0])], truth_weight=float(truth[2][0]),
             truth=observed, sampled={metric: evaluate(values[metric][1:], choice) for metric in METRICS},
             support=choice[3],
             reselected=(choice[0] != truth[0][0]) | (choice[1] != truth[1][0]))
        for mode, choice in modes.items()
    ]


def summary(draws):
    valid = draws[np.isfinite(draws)]
    if not len(valid):
        return dict(lo=math.nan, hi=math.nan, support_fraction=0., positive_fraction=math.nan)
    lo, hi = np.quantile(valid, [.025, .975])
    return dict(lo=lo, hi=hi, support_fraction=len(valid)/len(draws),
                positive_fraction=np.mean(valid > 0))


def aggregate(rows, all_five=False):
    """Aggregate complete paired endpoint curves with equal FT and base weights."""
    per_arm, per_pair = [], []
    scopes = {
        "common_seed42": [row for row in rows if row["base_seed"] == "42"],
        "e8_three_base_seeds": [row for row in rows if row["n_experts"] == "8"],
    }
    if all_five:
        scopes={"three_bases_five_horizons":rows}
    for scope, values in scopes.items():
        cells = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "target", "mode")
        arms = {}
        for key, cell in group(values, cells).items():
            expected_bases = {"42", "43", "44"} if scope in ("e8_three_base_seeds","three_bases_five_horizons") else {"42"}
            expected = {(base, seed) for base in expected_bases for seed in ("1","2","3")}
            if {(row["base_seed"], row["ft_seed"]) for row in cell} != expected or len(cell) != len(expected):
                continue
            arms[key] = cell
            details = dict(scope=scope, **dict(zip(cells, key)), n_bases=len(expected_bases), n_ft_seeds=3)
            for metric in METRICS:
                values_drawn = np.mean([row["sampled"][metric] for row in cell], axis=0)
                value = np.mean([row["truth"][metric] for row in cell])
                per_arm.append(dict(**details, metric=metric, observed=value, **summary(values_drawn)))
        for key, switched in arms.items():
            dataset, n_experts, pretrain, ft, target, mode = key
            if pretrain == ft:
                continue
            matched = arms.get((dataset, n_experts, pretrain, pretrain, target, mode))
            if matched is None:
                continue
            matched_by_seed = {(row["base_seed"], row["ft_seed"]): row for row in matched}
            details = dict(scope=scope, **dict(zip(cells, key)), n_bases=len(matched)//3, n_ft_seeds=3)
            for metric in METRICS:
                boot, point = [], []
                for row in switched:
                    comparison = matched_by_seed[(row["base_seed"], row["ft_seed"])]
                    boot.append(row["sampled"][metric] - comparison["sampled"][metric])
                    point.append(row["truth"][metric] - comparison["truth"][metric])
                per_pair.append(dict(**details, metric=metric, observed=np.mean(point),
                                     **summary(np.mean(boot, axis=0))))
    return per_arm, per_pair


def run_analysis(src, out, reps=10000, seed=188341, all_five=False):
    horizon_map=FULL_HORIZONS if all_five else HORIZONS
    curves = dict(endpoints(read_csv(src/"states.csv"),horizon_map))
    if all_five:
        import itertools
        expected=set(itertools.product(horizon_map,("1","4","8","16"),("adamw","muon"),
                                        ("adamw","muon"),("42","43","44"),("1","2","3")))
        if curves.keys()!=expected:
            raise ValueError("Incomplete full three-base endpoint cohort")
    by_pair = ("dataset", "n_experts", "pretrain_optimizer", "base_seed", "ft_seed")
    for key, cells in group([dict(zip(DESIGN, k)) for k in curves], by_pair).items():
        if len(cells) != 2:
            raise ValueError(f"Missing optimizer arm for {key}")
        left, right = (curves[tuple(cell[k] for k in DESIGN)] for cell in cells)
        for matched, switched in zip(left, right):
            verify_pair(matched, switched, key)
            if matched["base_model_sha256"] != switched["base_model_sha256"]:
                raise ValueError(f"Base checkpoints differ for {key}")

    streams = np.random.SeedSequence(seed).spawn(3)
    all_rows = [point for points in curves.values() for point in points]
    d0, d0_docs = resample_archive(src/"documents_d0.npz", all_rows, METRICS, np.random.default_rng(streams[0]), reps)
    if not np.allclose(d0["F"], d0["R"] + d0["W"], atol=5e-6):
        raise ValueError("Resampled D0 decomposition fails")
    d0_order = {row["state_id"]: index for index, row in enumerate(all_rows)}
    estimates, selection, coverage = [], [], []
    for stream, dataset in zip(streams[1:], horizon_map):
        subset = [row for row in all_rows if row["dataset"] == dataset]
        d1_order = {row["state_id"]: index for index, row in enumerate(subset)}
        d1, d1_docs = resample_archive(src/f"documents_d1_{dataset}.npz", subset, ("L",),
                                       np.random.default_rng(stream), reps)
        for key, points in curves.items():
            if key[0] != dataset:
                continue
            indices = [row["state_id"] for row in points]
            rows_d0 = [d0_order[state] for state in indices]
            rows_d1 = [d1_order[state] for state in indices]
            values = {metric: d0[metric][:, rows_d0] for metric in METRICS}
            values["L"] = d1["L"][:, rows_d1]
            for target in TARGETS[dataset]:
                estimated = threshold_samples(points, values, target, horizon_map)
                details = dict(zip(DESIGN, key))
                d1_boot = values["L"][1:]
                boot_support = ((d1_boot.min(axis=1) <= target) & (d1_boot.max(axis=1) >= target))
                coverage.append(dict(**details, target=target, primary=target == PRIMARY[dataset],
                                     full_data_supported=bool(estimated),
                                     joint_draw_support_fraction=np.mean(boot_support),
                                     min_L=min(values["L"][0]), max_L=max(values["L"][0]),
                                     d0_documents=d0_docs, d1_documents=d1_docs, repetitions=reps,
                                     seed=seed))
                for record in estimated:
                    estimates.append(dict(**details, **record))
                    support = record["support"]
                    selection.append(dict(**details, target=target, mode=record["mode"],
                                          observed_left=record["truth_left"],
                                          observed_right=record["truth_right"],
                                          observed_weight=record["truth_weight"],
                                          observed_L=record["truth"]["L"], observed_F=record["truth"]["F"],
                                          support_fraction=np.mean(support),
                                          changed_vertex_or_bracket_fraction=np.mean(record["reselected"][support])
                                          if np.any(support) else math.nan))
    arms, pairs = aggregate(estimates,all_five)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"threshold_bootstrap_arms.csv", arms)
    write_csv(out/"threshold_bootstrap_switches.csv", pairs)
    write_csv(out/"threshold_bootstrap_selection.csv", selection)
    write_csv(out/"threshold_bootstrap_coverage.csv", coverage)
    print(f"Analyzed {len(curves)} common-horizon learning curves with {reps:,} paired document draws")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--all-five-horizons", action="store_true", help="complete three-base five-horizon cohort")
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    run_analysis(args.input, args.out, args.repetitions, all_five=args.all_five_horizons)


if __name__ == "__main__":
    main()
