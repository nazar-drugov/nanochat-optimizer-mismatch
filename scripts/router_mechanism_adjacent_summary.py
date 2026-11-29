"""Compact summaries of the verified adjacent-checkpoint routing fits."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.router_mechanism_model import (
    DESIGN, OUTCOMES, cross_validation, deduplicate_intervals, group_fields,
    groups, lagged_models, normalize, read_csv, summarize_base_models,
    temporal_models, training_intervals, write_csv,
)
from scripts.router_mechanism_provisional import digest


ORIGINAL = {"starcoderdata": (60, 240, 960), "wikitext103": (60, 240, 720)}
LONG = (1920, 3200)
MODELS = ("adjacent_flip", "d1_adjacent_flip", "instability_balance_joint")
BLOCK = (*DESIGN, "steps", "base_seed")
FITS = (*DESIGN, "steps", "base_seed", "lag", "phase_filter", "model", "metric",
        "n_intervals", "n_runs", "status", "partial_r2", "residual_df",
        *(f"{name}_per_0_1" for name in OUTCOMES))


def supported_intervals(intervals):
    keys = (*DESIGN, "steps", "base_seed")
    for key, rows in sorted(groups(intervals, keys).items()):
        rows = deduplicate_intervals(rows)
        for split in ("d0", "d1"):
            n = sum(math.isfinite(row[f"{split}_adjacent_flip"]) for row in rows)
            status = "measured" if n == len(rows) else ("unavailable" if not n else "partial")
            if rows[0]["n_experts"] == 1:
                if any(row[f"{split}_adjacent_flip"] != 0. for row in rows if math.isfinite(row[f"{split}_adjacent_flip"])):
                    raise ValueError("Dense control contains adjacent routed changes")
                if n == len(rows):
                    status = "structural_zero"
            yield dict(**group_fields(keys, key), eval_set=split.upper(), n_physical_intervals=len(rows),
                       n_intervals_with_hard_routes=n, status=status)


def adjacent_fits(intervals):
    for (base_seed,), block in groups(intervals, ("base_seed",)).items():
        concurrent = (row for row in temporal_models(block) if row["analysis"] == "pooled_horizon")
        lagged = lagged_models(block)
        for row in (*concurrent, *lagged):
            if row["model"] in MODELS:
                yield {key: base_seed if key == "base_seed" else row[key] for key in FITS}


def summarize_predictions(folds, keep_base):
    keys = (*DESIGN, "steps", "model")
    if keep_base:
        keys = (*keys, "base_seed")
    for parts, rows in sorted(groups(folds, keys).items()):
        sample = [row for row in rows if math.isfinite(row["router_rmse_improvement"])]
        improvements = np.array([row["router_rmse_improvement"] for row in sample])
        baseline = [row["baseline_rmse"] for row in sample]
        yield dict(**group_fields(keys, parts), n_folds=len(rows), n_defined=len(sample),
                   n_improved=int(sum(improvements > 0)),
                   median_baseline_rmse=np.median(baseline) if sample else math.nan,
                   median_rmse_improvement=np.median(improvements) if sample else math.nan)


def original_horizon(row):
    return row["base_seed"] == 42 and row["steps"] in ORIGINAL[row["dataset"]]


def long_e8(row):
    return row["n_experts"] == 8 and row["steps"] in LONG


def build_summary(states, routes):
    included = [row for row in states if original_horizon(row) or long_e8(row)]
    intervals = list(training_intervals(included, routes))
    fits = sorted(adjacent_fits(intervals), key=lambda row: tuple(row[key] for key in
                  ("dataset", "steps", "n_experts", "pretrain_optimizer", "ft_optimizer",
                   "base_seed", "lag", "phase_filter", "model", "metric")))
    original = [row for row in intervals if original_horizon(row)]
    longer = [row for row in intervals if long_e8(row)]
    original_folds = cross_validation(original, MODELS)
    # Keep the same held-out FT fit for the longer runs, with all available
    # bases in the training pool and results grouped by the held-out base.
    long_folds = cross_validation(longer, MODELS)
    long_fits = [row for row in fits if long_e8(row)]
    sign_keys = (*DESIGN, "steps", "lag", "phase_filter", "model", "metric")
    signs = list(summarize_base_models(long_fits, sign_keys,
                                       tuple(f"{name}_per_0_1" for name in OUTCOMES)))
    return {
        "original_horizon_slopes": [row for row in fits if original_horizon(row)],
        "original_horizon_heldout": list(summarize_predictions(list(original_folds), keep_base=True)),
        "e8_long_base_slopes": long_fits,
        "e8_long_base_signs": signs,
        "e8_long_heldout": list(summarize_predictions(list(long_folds), keep_base=True)),
        "coverage": list(supported_intervals(intervals)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    states = [normalize(row) for row in read_csv(args.states)]
    routes = [row for path in args.intervals for row in read_csv(path)]
    results = build_summary(states, routes)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        write_csv(args.out / f"{name}.csv", rows)
    metadata = {
        "states_sha256": digest(args.states),
        "route_intervals_sha256": {str(path): digest(path) for path in args.intervals},
        "original_horizons": ORIGINAL,
        "e8_long_horizons": LONG,
        "original_cross_sparsity_base_seed": 42,
        "coefficients": "nats/token per 0.10 predictor increment",
        "held_out": "Complete fine-tuning trajectory, using matched interval controls",
    }
    (args.out / "input_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
