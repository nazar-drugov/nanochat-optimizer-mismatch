"""Analyze model-level router associations and paired optimizer switches offline."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np


DESIGN = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer")
SWITCH = DESIGN[:-1]
RUN = (*DESIGN, "base_model_sha256", "base_seed", "ft_seed")
OUTCOMES = ("forgetting", "F_route", "F_fixed")
SCORES = ("learning", *OUTCOMES, "reverse_order")
ROUTER = tuple(
    f"{split}_{name}"
    for split in ("d0", "d1")
    for name in ("flip_rate", "maxvio", "tv", "churn", "load_cv", "load_entropy_norm",
                 "load_tv_uniform", "soft_entropy_nats_mean", "soft_tv_base_current_mean")
)
PRIMARY = ("d0_flip_rate", "d0_maxvio", "d0_tv", "d1_flip_rate", "d1_maxvio", "d1_tv")
INTERVAL_METRICS = {
    "displacement_change": ("delta_d0_flip_rate",),
    "adjacent_flip": ("d0_adjacent_flip",),
    "imbalance_change": ("delta_d0_maxvio",),
    "imbalance_start": ("start_d0_maxvio",),
    "load_drift_change": ("delta_d0_tv",),
    "instability_balance_joint": ("d0_adjacent_flip", "delta_d0_maxvio"),
    "d1_adjacent_flip": ("d1_adjacent_flip",),
    "d1_displacement_change": ("delta_d1_flip_rate",),
    "d1_imbalance_change": ("delta_d1_maxvio",),
    "d1_load_drift_change": ("delta_d1_tv",),
}
MILESTONES = {
    "starcoderdata": (.50, .75, 1., 1.15, 1.30, 1.40, 1.50, 1.65, 1.80),
    "wikitext103": (.05, .08, .10, .12, .15, .20, .25, .30, .35),
}
ENDPOINT_TARGET = {"starcoderdata": 1.50, "wikitext103": .25}
NUMERIC = {*SCORES, *ROUTER, "lr", "applied_lr", "lr_multiplier"}
INTEGER = {"n_experts", "steps", "checkpoint_step", "prev_step", "base_seed", "ft_seed",
           "warmup_steps", "decay_steps", "decay_start"}


def read_csv(path):
    with Path(path).open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns=()):
    columns = tuple(dict.fromkeys((*columns, *(key for row in rows for key in row))))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: value if not isinstance(value, (float, np.floating))
                          or math.isfinite(value) else "" for key, value in row.items()} for row in rows)


def number(value):
    return math.nan if value is None or value == "" else float(value)


def normalize(row):
    typed = dict(row)
    for key in NUMERIC:
        typed[key] = number(row.get(key))
    for key in INTEGER & row.keys():
        typed[key] = int(row[key]) if str(row[key]).lstrip("-").isdigit() else None
    if typed.get("base_model_sha256") is None or not typed["base_model_sha256"]:
        raise ValueError(f"Missing pinned base model for {typed['run_id']}")
    if not np.isclose(typed["forgetting"], typed["F_route"] + typed["F_fixed"], atol=5e-6):
        raise ValueError(f"Replay decomposition fails at {typed['run_id']}:{typed['checkpoint_step']}")
    return typed


def measured_baseline(first):
    # Step zero is the genuine initial evaluation recorded with the run. It
    # has no FT checkpoint directory or measured adjacent-flip statistic.
    baseline = dict(first, checkpoint_step=0, state_id="", phase="baseline", applied_lr=0.)
    baseline.update({key: 0. for key in SCORES})
    baseline.update({key: math.nan for key in ROUTER})
    for split in ("d0", "d1"):
        for name in ("flip_rate", "tv", "churn", "soft_tv_base_current_mean"):
            key = f"{split}_{name}"
            baseline[key] = 0. if math.isfinite(first[key]) else math.nan
        for name in ("maxvio", "load_cv", "load_entropy_norm", "load_tv_uniform"):
            baseline[f"{split}_{name}"] = number(first.get(f"{split}_base_{name}"))
    return baseline


def ordered_trajectory(rows):
    points = sorted(rows, key=lambda row: row["checkpoint_step"])
    if points[0]["checkpoint_step"] != 0 and points[0]["prev_step"] == 0:
        return [measured_baseline(points[0]), *points]
    return points


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def group_fields(keys, values):
    return dict(zip(keys, values))


def finite_rows(rows, keys):
    return [row for row in rows if all(math.isfinite(row[key]) for key in keys)]


def ranks(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values))
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def correlation(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return math.nan
    return np.corrcoef(x, y)[0, 1]


def run_correlations(states):
    for (run_id,), rows in groups(states, ("run_id",)).items():
        rows = [row for row in rows if row["checkpoint_step"] > 0]
        if len(rows) < 2:
            continue
        details = {key: rows[0][key] for key in (*RUN, "steps", "lr")}
        for metric in ROUTER:
            for outcome in OUTCOMES:
                sample = finite_rows(rows, (metric, outcome))
                if not sample:
                    continue
                x = [row[metric] for row in sample]
                y = [row[outcome] for row in sample]
                yield dict(run_id=run_id, **details, metric=metric, outcome=outcome,
                           n_checkpoints=len(sample), spearman=correlation(ranks(x), ranks(y)),
                           pearson=correlation(x, y))


def phase_label(previous, current):
    return previous["phase"] if previous["phase"] == current["phase"] else (
        f"{previous['phase']}→{current['phase']}")


def training_intervals(states, routing):
    adjacent = {}
    for row in routing:
        key = row["prev_state_id"], row["state_id"], row["eval_set"].lower()
        if key in adjacent:
            raise ValueError(f"Duplicated route interval {key}")
        adjacent[key] = number(row["adjacent_flip_fraction"])
    for (run_id,), trajectory in groups(states, ("run_id",)).items():
        rows = ordered_trajectory(trajectory)
        if len({row["checkpoint_step"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicated step for {run_id}")
        for previous, current in zip(rows, rows[1:]):
            prev_step = previous["checkpoint_step"]
            step = current["checkpoint_step"]
            if (current["prev_step"], current["prev_state_id"]) != (prev_step, previous["state_id"]):
                raise ValueError(f"Saved predecessor differs for {run_id}:{step}")
            physical_pair = previous["state_id"], current["state_id"]
            details = {key: current[key] for key in (*RUN, "steps", "lr")}
            result = dict(run_id=run_id, **details, prev_state_id=physical_pair[0],
                          state_id=physical_pair[1], prev_step=prev_step, checkpoint_step=step,
                          elapsed_steps=step - prev_step,
                          phase=current.get("interval_phase", phase_label(previous, current)),
                          phase_transition=current.get("interval_phase", "mixed") == "mixed"
                          if "interval_phase" in current else previous["phase"] != current["phase"],
                          log_end_step=math.log1p(step), log_elapsed=math.log(step - prev_step),
                          applied_lr_start=previous["applied_lr"], applied_lr_end=current["applied_lr"])
            for key in (*SCORES, *PRIMARY):
                difference = current[key] - previous[key]
                result[f"start_{key}"] = previous[key]
                result[f"delta_{key}"] = difference
                result[f"rate_{key}"] = difference / (step - prev_step)
            for split in ("d0", "d1"):
                result[f"{split}_adjacent_flip"] = adjacent.get((*physical_pair, split), math.nan)
            yield result


def deduplicate_intervals(rows):
    """Count a shared-prefix interval once within each fitted model."""
    chosen = {}
    for row in rows:
        pair = row["prev_state_id"], row["state_id"]
        if pair not in chosen:
            chosen[pair] = row
    return list(chosen.values())


def controls(rows, continuous, categories):
    vectors = [np.ones(len(rows))]
    vectors.extend(np.array([row[key] for row in rows]) for key in continuous)
    for category in categories:
        labels = [tuple(row[key] for key in category) for row in rows]
        # With an intercept, every category can omit its reference level.
        for label in sorted(set(labels))[1:]:
            vectors.append(np.array([value == label for value in labels], dtype=float))
    return np.column_stack(vectors)


def estimate(rows, predictors, continuous, categories, *, outcome_prefix="delta_"):
    outcomes = tuple(outcome_prefix + name for name in OUTCOMES)
    rows = finite_rows(rows, (*predictors, *continuous, *outcomes))
    n = len(rows)
    diagnostic = dict(n_intervals=n, n_runs=len({row["run_id"] for row in rows}),
                      control_rank=0, predictor_rank=0, residual_df=0, condition_number=math.nan,
                      partial_r2=math.nan)
    if n == 0:
        return dict(status="missing_data", **diagnostic), {}
    c = controls(rows, continuous, categories)
    # Fit one shared design and sample for F, R and W, retaining F = R + W.
    x = np.array([[row[key] for key in predictors] for row in rows])
    y = np.array([[row[key] for key in outcomes] for row in rows])
    joint = np.concatenate((x, y), axis=1)
    c_fit, _, rank_c, _ = np.linalg.lstsq(c, joint, rcond=1e-10)
    residual = joint - c @ c_fit
    residual_x = residual[:, :len(predictors)]
    residual_y = residual[:, len(predictors):]
    tolerance = 1e-9 * np.maximum(1., np.linalg.norm(x, axis=0))
    spread = np.linalg.norm(residual_x, axis=0)
    keep = spread > tolerance
    diagnostic.update(control_rank=rank_c, residual_df=n - rank_c)
    if not np.any(keep):
        return dict(status="no_predictor_variation_after_controls", **diagnostic), {}
    if not np.all(keep):
        return dict(status="rank_deficient_predictors", **diagnostic), {}
    scaled_x = residual_x / spread
    fit, _, rank_x, singular = np.linalg.lstsq(scaled_x, residual_y, rcond=1e-10)
    diagnostic.update(predictor_rank=rank_x, residual_df=n - rank_c - rank_x,
                      condition_number=singular[0] / singular[-1] if singular[-1] else math.inf)
    if rank_x != len(predictors):
        return dict(status="rank_deficient_predictors", **diagnostic), {}
    if diagnostic["residual_df"] <= 0:
        return dict(status="no_residual_degrees_of_freedom", **diagnostic), {}
    full_residual = residual_y - scaled_x @ fit
    ss_base = np.dot(residual_y[:, 0], residual_y[:, 0])
    if ss_base > 1e-18:
        diagnostic["partial_r2"] = 1 - np.dot(full_residual[:, 0], full_residual[:, 0]) / ss_base
    coefficients = fit / spread[:, None]
    slopes = {metric: dict(zip(OUTCOMES, coefficients[index]))
              for index, metric in enumerate(predictors)}
    return dict(status="ok", **diagnostic), slopes


def coefficient_rows(details, rows, specs, continuous, categories):
    for model, metrics in specs.items():
        stats, fitted = estimate(rows, metrics, continuous, categories)
        for metric in metrics:
            slopes = fitted.get(metric, {})
            # Route fractions are expressed per 10 percentage points. For
            # MaxVio, the unit is 0.1 overload above uniform.
            fields = {f"{key}_per_0_1": .1 * slopes.get(key, math.nan) for key in OUTCOMES}
            yield dict(**details, model=model, metric=metric, **stats, **fields)


def temporal_models(intervals):
    # Step-zero enters the evidence as a genuine interval endpoint. It is
    # omitted from fits to avoid the common forced jump from baseline.
    eligible = [row for row in intervals if row["prev_step"] > 0]
    actions = {
        "per_run": ((*DESIGN, "base_seed", "ft_seed", "steps", "run_id"),
                    ("delta_learning", "log_end_step", "log_elapsed"), (("phase",),)),
        "per_base_horizon": ((*DESIGN, "base_seed", "steps"),
                             ("delta_learning",),
                             (("run_id",), ("prev_step", "checkpoint_step", "phase"))),
        "pooled_horizon": ((*DESIGN, "steps"), ("delta_learning",),
                           (("run_id",), ("prev_step", "checkpoint_step", "phase"))),
    }
    for analysis, (keys, continuous, categories) in actions.items():
        for group, rows in groups(eligible, keys).items():
            if rows[0]["n_experts"] == 1:
                continue
            rows = deduplicate_intervals(rows)
            details = dict(analysis=analysis, **group_fields(keys, group), lag=0,
                           phase_filter="all_with_transition_labels")
            yield from coefficient_rows(details, rows, INTERVAL_METRICS, continuous, categories)
            if analysis != "per_run":
                regular = [row for row in rows if not row["phase_transition"]]
                details["phase_filter"] = "exclude_transitions"
                yield from coefficient_rows(details, regular, INTERVAL_METRICS, continuous, categories)


def lagged_intervals(intervals):
    lagged_columns = tuple(dict.fromkeys(key for cols in INTERVAL_METRICS.values() for key in cols))
    for rows in groups(intervals, ("run_id",)).values():
        rows = sorted(rows, key=lambda row: row["prev_step"])
        for lag, current in zip(rows, rows[1:]):
            if lag["state_id"] != current["prev_state_id"] or lag["prev_step"] == 0:
                continue
            # These records are observations on a three-state path. Two
            # physically identical recent intervals can have different lags.
            row = dict(current, current_prev_state_id=current["prev_state_id"],
                       prev_state_id=lag["prev_state_id"], lag_step=lag["prev_step"],
                       lag_phase=lag["phase"], lag_learning=lag["delta_learning"])
            row.update({f"lag_{key}": lag[key] for key in lagged_columns})
            yield row


def lagged_models(intervals):
    keys = (*DESIGN, "steps")
    specs = {model: tuple("lag_" + key for key in metrics) for model, metrics in INTERVAL_METRICS.items()}
    for group, rows in groups(list(lagged_intervals(intervals)), keys).items():
        if rows[0]["n_experts"] == 1:
            continue
        details = dict(analysis="pooled_horizon", **group_fields(keys, group), lag=1,
                       phase_filter="all_with_transition_labels")
        yield from coefficient_rows(details, deduplicate_intervals(rows), specs,
                                    ("delta_learning", "start_forgetting", "lag_learning"),
                                    (("run_id",), ("lag_step", "prev_step", "checkpoint_step",
                                                   "phase", "lag_phase")))


def cross_validation(intervals, models=("adjacent_flip", "displacement_change", "imbalance_change",
                                       "instability_balance_joint", "load_drift_change")):
    """Predict held-out FT replicates whose time/phase cells exist in training."""
    for key, group in groups(intervals, (*DESIGN, "steps")).items():
        if key[1] == 1:
            continue
        group = [row for row in group if row["prev_step"] > 0]
        for name in models:
            metrics = INTERVAL_METRICS[name]
            sample = deduplicate_intervals(finite_rows(group, (*metrics, "delta_learning", "delta_forgetting")))
            for (base_seed, ft_seed), test in groups(sample, ("base_seed", "ft_seed")).items():
                train = [row for row in sample if (row["base_seed"], row["ft_seed"]) != (base_seed, ft_seed)]
                if not train:
                    continue
                cell = ("prev_step", "checkpoint_step", "phase")
                train_cells = {tuple(row[col] for col in cell) for row in train}
                test = [row for row in test if tuple(row[col] for col in cell) in train_cells]
                if not test:
                    continue
                by_phase = controls([*train, *test], ("delta_learning",), (cell,))
                x = np.array([[row[metric] for metric in metrics] for row in [*train, *test]])
                y_train = np.array([row["delta_forgetting"] for row in train])
                y_test = np.array([row["delta_forgetting"] for row in test])
                errors = []
                for design in (by_phase, np.column_stack([by_phase, x])):
                    coefs, _, rank, _ = np.linalg.lstsq(design[:len(train)], y_train, rcond=1e-10)
                    if rank == design.shape[1] and len(train) > rank:
                        errors.append(float(np.sqrt(np.mean((y_test - design[len(train):] @ coefs) ** 2))))
                    else:
                        errors.append(math.nan)
                yield dict(**group_fields((*DESIGN, "steps"), key), model=name,
                           base_seed=base_seed, ft_seed=ft_seed, n_train=len(train), n_test=len(test),
                           baseline_rmse=errors[0], router_rmse=errors[1],
                           router_rmse_improvement=errors[0] - errors[1])


def extrema(points, target, axis, *, minimize=False):
    """Return the first upward crossing or restricted F minimum on a polyline."""
    if not points:
        return None
    if minimize:
        lo = min(row["learning"] for row in points)
        hi = max(row["learning"] for row in points)
        if not lo <= target <= hi:
            return None
        candidates = [(row, row, 0.) for row in points if row["learning"] >= target]
    else:
        candidates = []
        if points[0]["learning"] == target:
            return points[0], points[0], 0.
    for left, right in zip(points, points[1:]):
        l0, l1 = left["learning"], right["learning"]
        if not minimize and l0 < target == l1:
            return right, right, 0.
        if l0 < target < l1 or (minimize and l1 < target < l0):
            candidate = left, right, (target - l0) / (l1 - l0)
            if not minimize:
                return candidate
            candidates.append(candidate)
    if candidates:
        return min(candidates, key=lambda match: (blend(match, "forgetting"), blend(match, axis)))
    return None


def blend(match, field):
    left, right, weight = match
    return left[field] if weight == 0. else (1 - weight) * left[field] + weight * right[field]


def encode_match(match, axis):
    left, right, weight = match
    coordinates = dict(crossing_axis=blend(match, axis), left_axis=left[axis], right_axis=right[axis],
                       interpolation_weight=weight, interpolated=left is not right,
                       left_state_id=left["state_id"], right_state_id=right["state_id"],
                       left_lr=left["lr"], right_lr=right["lr"])
    return dict(**coordinates, **{key: blend(match, key) for key in (*SCORES, *ROUTER)})


def endpoints(states):
    return [row for row in states if row["steps"] == row["checkpoint_step"]]


def milestone_rows(states):
    for (run_id,), rows in groups(states, ("run_id",)).items():
        points = ordered_trajectory(rows)
        details = {key: points[0][key] for key in (*RUN, "steps", "lr")}
        for target in MILESTONES[points[0]["dataset"]]:
            match = extrema(points, target, "checkpoint_step")
            extra = encode_match(match, "checkpoint_step") if match else {}
            yield dict(run_id=run_id, **details, target=target, supported=match is not None,
                       lower_learning=min(row["learning"] for row in points),
                       upper_learning=max(row["learning"] for row in points),
                       falling_segments=sum(right["learning"] < left["learning"]
                                            for left, right in zip(points, points[1:])), **extra)


def endpoint_milestones(states):
    cohorts = {
        "all_completed": states,
        "short_common": [row for row in states if row["steps"] <= 960],
    }
    for scope, cohort in cohorts.items():
        for parts, rows in groups(cohort, RUN).items():
            points = sorted(rows, key=lambda row: row["steps"])
            if len(points) < 2:
                continue
            dataset = points[0]["dataset"]
            for target in MILESTONES[dataset]:
                match = extrema(points, target, "steps", minimize=True)
                measured = min((row for row in points if row["learning"] >= target),
                               key=lambda row: row["forgetting"], default=None) if match else None
                same_learning = exact_learning_minimum(points, target) if match else None
                yield dict(**group_fields(RUN, parts), scope=scope, target=target,
                           primary=target == ENDPOINT_TARGET[dataset], supported=match is not None,
                           n_endpoints=len(points), included_horizons=";".join(str(row["steps"])
                                                                             for row in points),
                           lower_learning=min(row["learning"] for row in points),
                           upper_learning=max(row["learning"] for row in points),
                           measured_only_F=measured["forgetting"] if measured else math.nan,
                           measured_only_horizon=measured["steps"] if measured else math.nan,
                           exact_learning_F=blend(same_learning, "forgetting") if same_learning else math.nan,
                           **(encode_match(match, "steps") if match else {}))


def exact_learning_minimum(points, target):
    candidates = [(row, row, 0.) for row in points if row["learning"] == target]
    for left, right in zip(points, points[1:]):
        lo, hi = left["learning"], right["learning"]
        if min(lo, hi) < target < max(lo, hi):
            candidates.append((left, right, (target - lo) / (hi - lo)))
    return min(candidates, key=lambda match: blend(match, "forgetting"), default=None)


def verify_pair(matched, switched, key):
    for field in ("tokens", "train_data_sha256", "final_data_fingerprint",
                  "d0_source_sha256", "d1_source_sha256"):
        if matched.get(field) != switched.get(field):
            raise ValueError(f"Optimizer switch pair disagrees on {field}: {key}")


def paired_switch(rows, key_part, *, fields=(*SCORES, *ROUTER)):
    """Signed switch-minus-match effects for a fixed pretrained model and FT seed."""
    keys = (*SWITCH, "base_model_sha256", "base_seed", "ft_seed", *key_part)
    for group_key, points in groups(rows, keys).items():
        by_arm = {row["ft_optimizer"]: row for row in points}
        if len(by_arm) != len(points):
            raise ValueError(f"Ambiguous optimizer switch pair: {group_key}")
        base_opt = points[0]["pretrain_optimizer"]
        if base_opt not in by_arm or len(by_arm) != 2:
            continue
        matched = by_arm[base_opt]
        switched = next(row for arm, row in by_arm.items() if arm != base_opt)
        supported = matched.get("supported", True) and switched.get("supported", True)
        result = dict(**group_fields(keys, group_key), switched_optimizer=switched["ft_optimizer"],
                      supported=supported)
        for label, row in (("matched", matched), ("switched", switched)):
            result.update({f"{label}_{k}": row[k] for k in (
                "run_id", "state_id", "lr", "prev_step", "phase", "crossing_axis", "left_axis",
                "right_axis", "left_state_id", "right_state_id", "interpolated", "left_lr",
                "right_lr", "included_horizons") if k in row})
        if supported:
            verify_pair(matched, switched, group_key)
            same_predecessor = matched.get("prev_step") == switched.get("prev_step")
            for metric in fields:
                if metric.endswith("adjacent_flip") and not same_predecessor:
                    continue
                left, right = matched.get(metric, math.nan), switched.get(metric, math.nan)
                result[f"matched_{metric}"] = left
                result[f"switched_{metric}"] = right
                result[f"delta_{metric}"] = right - left
        yield result


def complete_learning_support(pairs, keys):
    """Mark complete support by design stratum, keeping unsupported pairs visible."""
    for rows in groups(pairs, keys).values():
        complete = all(row["supported"] for row in rows)
        for row in rows:
            row["all_available_pairs_supported"] = complete
    return pairs


def cross_setting_support(rows):
    for by_target in groups(rows, ("dataset", "steps", "target")).values():
        complete = all(row["supported"] for row in by_target)
        for row in by_target:
            row["all_available_settings_supported"] = complete
    return rows


def integrate_switches(rows):
    keys = (*SWITCH, "base_model_sha256", "base_seed", "ft_seed", "steps")
    support = (*SWITCH, "steps")
    target_sets = defaultdict(set)
    for row in rows:
        if row["all_available_pairs_supported"]:
            target_sets[tuple(row[key] for key in support)].add(row["target"])
    for key, by_pair in groups(rows, keys).items():
        stratum = tuple(by_pair[0][field] for field in support)
        common = target_sets[stratum]
        by_pair = sorted((row for row in by_pair if row["target"] in common),
                         key=lambda row: row["target"])
        if len(by_pair) < 2:
            continue
        x = np.array([row["target"] for row in by_pair])
        details = dict(**group_fields(keys, key), lower_target=x[0], upper_target=x[-1],
                       n_targets=len(x), targets=";".join(map(str, x)))
        for metric in (*SCORES, *PRIMARY):
            vals = np.array([row["delta_" + metric] for row in by_pair])
            # Average signed area in learning units (trapezoid rule).
            details["delta_" + metric] = np.sum(np.diff(x) * (vals[:-1] + vals[1:]) / 2.) / (x[-1] - x[0])
        yield details


def horizon_pairs(rows, mode):
    keys = (*RUN, "lr") if mode == "same_lr_grid" else RUN
    for parts, points in groups(rows, keys).items():
        points = sorted(points, key=lambda row: row["steps"])
        horizons = [row["steps"] for row in points]
        if len(set(horizons)) != len(points):
            raise ValueError(f"Duplicate {mode} endpoint in horizon curve {parts}")
        for left, right in zip(points, points[1:]):
            details = dict(**group_fields(RUN, parts[:len(RUN)]), cohort=mode,
                           lower_run_id=left["run_id"], upper_run_id=right["run_id"],
                           lower_steps=left["steps"], upper_steps=right["steps"],
                           lower_lr=left["lr"], upper_lr=right["lr"], same_lr=left["lr"] == right["lr"])
            for metric in (*SCORES, *ROUTER):
                details["delta_" + metric] = right[metric] - left[metric]
            yield details


def horizon_models(contrasts):
    keys = (*DESIGN, "cohort")
    specs = {key: ("delta_" + key,) for key in PRIMARY}
    for parts, rows in groups(contrasts, keys).items():
        if rows[0]["n_experts"] == 1:
            continue
        rows = [dict(row, run_id=row["upper_run_id"]) for row in rows]
        details = dict(**group_fields(keys, parts))
        categories = (("lower_steps", "upper_steps"),)
        if rows[0]["cohort"].startswith("same_lr"):
            categories = (*categories, ("lower_lr",))
        for metric in PRIMARY:
            pairs = finite_rows(rows, ("delta_" + metric, "delta_forgetting"))
            x = [row["delta_" + metric] for row in pairs]
            y = [row["delta_forgetting"] for row in pairs]
            yield dict(**details, scope="pooled_raw", model=metric, metric="delta_" + metric,
                       n_intervals=len(pairs), spearman=correlation(ranks(x), ranks(y)))
        continuous = ("delta_learning",)
        yield from coefficient_rows(dict(**details, scope="pooled"), rows, specs, continuous, categories)
        for (base_seed,), base_rows in groups(rows, ("base_seed",)).items():
            yield from coefficient_rows(dict(**details, scope="base", base_seed=base_seed),
                                        base_rows, specs, continuous, categories)


def lr_grid_changes(rows):
    keys = (*RUN, "steps")
    for parts, points in groups(rows, keys).items():
        points = sorted(points, key=lambda row: row["lr"])
        lrs = [row["lr"] for row in points]
        if len(set(lrs)) != len(lrs):
            raise ValueError(f"Duplicate LR at fixed horizon {parts}")
        for low, high in zip(points, points[1:]):
            result = dict(**group_fields(keys, parts), run_id=high["run_id"],
                          lower_lr=low["lr"], upper_lr=high["lr"], log_lr_ratio=math.log(high["lr"]/low["lr"]))
            result.update({"delta_" + metric: high[metric] - low[metric] for metric in (*SCORES, *PRIMARY)})
            yield result


def lr_grid_models(contrasts):
    keys = (*DESIGN, "steps")
    specs = {key: ("delta_" + key,) for key in PRIMARY}
    for parts, rows in groups(contrasts, keys).items():
        if rows[0]["n_experts"] == 1:
            continue
        yield from coefficient_rows(group_fields(keys, parts), rows, specs, ("delta_learning",),
                                    (("ft_seed",), ("lower_lr", "upper_lr")))


def mismatch_models(contrasts):
    keys = (*SWITCH, "steps")
    specs = {key: ("delta_" + key,) for key in (*PRIMARY, "d0_adjacent_flip", "d1_adjacent_flip")}
    for parts, rows in groups(contrasts, keys).items():
        if rows[0]["n_experts"] == 1:
            continue
        rows = [dict(row, run_id=row["matched_run_id"], **{
            "delta_" + key: row.get("delta_" + key, math.nan)
            for key in ("d0_adjacent_flip", "d1_adjacent_flip") if "delta_" + key not in row})
                for row in rows if row["checkpoint_step"] > 0]
        yield from coefficient_rows(group_fields(keys, parts), rows, specs, ("delta_learning",),
                                    (("checkpoint_step",), ("run_id",)))


def exact_sign_test(positive, negative):
    n = positive + negative
    if n == 0:
        return math.nan
    return min(1., 2. * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2 ** n)


def seed_summaries(rows, strata, metrics, *, ft_count=3):
    """Average only complete FT seed blocks; signs reflect independent bases."""
    for parts, points in groups(rows, strata).items():
        for metric in metrics:
            samples = []
            for (base_seed,), block in groups(points, ("base_seed",)).items():
                values = [row[metric] for row in block if metric in row and math.isfinite(row[metric])]
                if len(values) != ft_count or len({row["ft_seed"] for row in block}) != ft_count:
                    continue
                samples.append((base_seed, np.mean(values), np.std(values, ddof=1)))
            values = [avg for _, avg, _ in samples]
            positive = sum(value > 1e-10 for value in values)
            negative = sum(value < -1e-10 for value in values)
            pooled = dict(**group_fields(strata, parts), metric=metric, n_bases=len(values),
                          positive_bases=positive, negative_bases=negative,
                          flat_bases=len(values) - positive - negative,
                          mean=np.mean(values) if values else math.nan,
                          sd_across_bases=np.std(values, ddof=1) if len(values) > 1 else math.nan,
                          p_two_sided_sign=exact_sign_test(positive, negative) if len(values) >= 2 else math.nan)
            for base_seed, avg, sd in samples:
                pooled[f"base_{base_seed}_mean"] = avg
                pooled[f"base_{base_seed}_ft_sd"] = sd
            yield pooled


def summarize_base_models(rows, strata, metrics):
    for parts, group in groups(rows, strata).items():
        for metric in metrics:
            values = {row["base_seed"]: row[metric] for row in group
                      if row["status"] == "ok" and math.isfinite(row[metric])}
            positive = sum(value > 1e-10 for value in values.values())
            negative = sum(value < -1e-10 for value in values.values())
            yield dict(**group_fields(strata, parts), outcome=metric, n_bases=len(values),
                       positive_bases=positive, negative_bases=negative,
                       flat_bases=len(values) - positive - negative,
                       p_two_sided_sign=exact_sign_test(positive, negative)
                       if len(values) >= 2 else math.nan,
                       **{f"base_{seed}_slope_per_0_1": value for seed, value in values.items()})


def prepare_model_tables(states, routes, grid):
    steps_key = (*SWITCH, "steps", "checkpoint_step")
    learning_key = (*SWITCH, "steps", "target")
    minimum_key = (*SWITCH, "scope", "target")
    metrics = (*SCORES, *PRIMARY, "d0_adjacent_flip", "d1_adjacent_flip")
    switch_fields = (*SCORES, *ROUTER, "d0_adjacent_flip", "d1_adjacent_flip")
    switch_metrics = tuple("delta_" + metric for metric in metrics)

    intervals = list(training_intervals(states, routes))
    intervals_by_state = {(row["run_id"], row["checkpoint_step"]): row for row in intervals}
    trajectory_states = [
        dict(row, **{key: intervals_by_state.get((row["run_id"], row["checkpoint_step"]), {})
                     .get(key, math.nan) for key in ("d0_adjacent_flip", "d1_adjacent_flip")})
        for row in states
    ]
    all_endpoints = endpoints(trajectory_states)
    if len(all_endpoints) != len({row["run_id"] for row in states}):
        raise ValueError("A selected-LR trajectory is missing its unique endpoint")
    at_step = list(paired_switch(trajectory_states, ("steps", "checkpoint_step"), fields=switch_fields))
    milestones = list(milestone_rows(trajectory_states))
    at_learning = complete_learning_support(
        list(paired_switch(milestones, ("steps", "target"))), learning_key)
    at_learning = cross_setting_support(at_learning)
    integrated = list(integrate_switches(at_learning))
    headline = list(endpoint_milestones(all_endpoints))
    endpoint_pair = complete_learning_support(
        list(paired_switch(headline, ("scope", "target"),
                           fields=(*SCORES, *ROUTER, "measured_only_F", "exact_learning_F"))),
        minimum_key)
    selected_horizon_changes = list(horizon_pairs(all_endpoints, "selected_lr"))
    horizon = [
        *selected_horizon_changes,
        *(dict(row, cohort="same_lr_selected") for row in selected_horizon_changes if row["same_lr"]),
        *horizon_pairs(endpoints(grid), "same_lr_grid"),
    ]
    lr = list(lr_grid_changes(endpoints(grid)))
    fits = [*temporal_models(intervals), *lagged_models(intervals)]
    horizon_fits = list(horizon_models(horizon))
    across_horizon_signs = list(summarize_base_models(
        [row for row in horizon_fits if row["scope"] == "base"],
        (*DESIGN, "cohort", "model", "metric"),
        tuple(key + "_per_0_1" for key in OUTCOMES)))
    within_run_signs = list(summarize_base_models(
        [row for row in fits if row["analysis"] == "per_base_horizon"],
        (*DESIGN, "steps", "phase_filter", "model", "metric"),
        tuple(key + "_per_0_1" for key in OUTCOMES)))
    return {
        "intervals": intervals,
        "individual_correlations": list(run_correlations(trajectory_states)),
        "within_run_slopes": fits,
        "within_run_base_signs": within_run_signs,
        "heldout_ft_prediction": list(cross_validation(intervals)),
        "learning_crossings": milestones,
        "matched_learning_minima": headline,
        "mismatch_steps": at_step,
        "mismatch_step_seed_blocks": list(seed_summaries(at_step, steps_key, switch_metrics)),
        "mismatch_steps_slopes": list(mismatch_models(at_step)),
        "mismatch_learning": at_learning,
        "mismatch_learning_seed_blocks": list(seed_summaries(
            [row for row in at_learning if row["all_available_pairs_supported"]],
            learning_key, switch_metrics[:-2])),
        "mismatch_integrated_learning": integrated,
        "mismatch_integrated_learning_seed_blocks": list(seed_summaries(
            integrated, (*SWITCH, "steps", "lower_target", "upper_target"), switch_metrics[:-2])),
        "mismatch_minimum_forgetting": endpoint_pair,
        "mismatch_minimum_forgetting_seed_blocks": list(seed_summaries(
            [row for row in endpoint_pair if row["all_available_pairs_supported"]],
            minimum_key, (*switch_metrics[:-2], "delta_measured_only_F", "delta_exact_learning_F"))),
        "horizon_differences": horizon,
        "horizon_slopes": horizon_fits,
        "horizon_base_signs": across_horizon_signs,
        "lr_grid_differences": lr,
        "lr_grid_slopes": list(lr_grid_models(lr)),
    }


def average_rows(rows, coordinates, metric):
    for axis, points in sorted(groups(rows, (coordinates,)).items()):
        # The pretraining seed is the population block. Keeping the three
        # FT trajectories within each block also gives meaningful conditional
        # spread when only base 42 is available.
        by_base = groups(points, ("base_seed",))
        seed_values = [[row.get(metric, math.nan) for row in block] for block in by_base.values()]
        seed_values = [vals for vals in seed_values if len(vals) == 3 and np.isfinite(vals).all()]
        if not seed_values:
            continue
        summarize = np.mean(seed_values, axis=1) if len(seed_values) > 1 else seed_values[0]
        yield axis[0], np.mean(summarize), np.std(summarize, ddof=1), len(seed_values)


def draw_series(ax, rows, axis, metric, color, label, *, ls="-"):
    series = list(average_rows(rows, axis, metric))
    if not series:
        return
    x, y, sd, _ = np.array(series).T
    ax.plot(x, y, marker=".", lw=1.2, color=color, ls=ls, label=label)
    ax.fill_between(x, y - sd, y + sd, alpha=.12, color=color, linewidth=0)


def plot_displacement_slopes(tables, out, plt):
    datasets = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
    labels = {"adamw": "AdamW", "muon": "Muon"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [2.1, 1]})
    for (dataset, name), (left_ax, right_ax) in zip(datasets.items(), axes):
        rows = [row for row in tables["within_run_slopes"]
                if row["dataset"] == dataset and row["analysis"] == "pooled_horizon"
                and row["steps"] == (960 if dataset == "starcoderdata" else 720)
                and row["lag"] == 0 and row["model"] == "displacement_change"
                and row["phase_filter"] == "all_with_transition_labels" and row["status"] == "ok"]
        rows.sort(key=lambda row: (row["n_experts"], row["pretrain_optimizer"], row["ft_optimizer"]))
        if rows:
            index = np.arange(len(rows))
            for metric, color, label in (("forgetting", "#2A678E", "Forgetting, F"),
                                         ("F_route", "#CD673D", "Replay reduction, R")):
                left_ax.plot(index, [row[f"{metric}_per_0_1"] for row in rows],
                             "o", color=color, label=label)
            left_ax.axhline(0, linewidth=.7, color=".5")
            left_ax.set_xticks(index, [f"E{row['n_experts']} {labels[row['pretrain_optimizer']][0]}→"
                                      f"{labels[row['ft_optimizer']][0]}" for row in rows],
                               rotation=55, ha="right", fontsize=8)
            left_ax.set_ylabel("Nats/token per +10 pp displacement")
            left_ax.set_title(name + " · Adjusted within-run increment")
            left_ax.legend(fontsize=8)
            left_ax.grid(axis="y", alpha=.2)
        cv = [row["router_rmse_improvement"] for row in tables["heldout_ft_prediction"]
              if row["dataset"] == dataset and row["model"] == "displacement_change"
              and row["steps"] == (960 if dataset == "starcoderdata" else 720)
              and math.isfinite(row["router_rmse_improvement"])]
        if cv:
            cv = np.asarray(cv)
            right_ax.hist(cv, bins=12, color="#7399AE", edgecolor="white")
            right_ax.axvline(0, color=".3", linewidth=.8)
            right_ax.set_title(f"Held-out FT folds improved: {sum(cv > 0)}/{len(cv)}")
            right_ax.set_xlabel("Baseline RMSE − router RMSE")
            right_ax.set_ylabel("Fold count")
    fig.savefig(out/"displacement_slopes_and_prediction.png", dpi=150)
    plt.close(fig)


def plot_tables(states, tables, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.plot_styles import PRETRAIN_COLORS, pair_style
    pairs = (("adamw", "adamw"), ("adamw", "muon"),
             ("muon", "adamw"), ("muon", "muon"))
    columns = {"learning": "Learning (nats/token)", "forgetting": "Forgetting (nats/token)",
               "F_route": "Replay reduction (nats/token)", "d0_flip_rate": "D0 base displacement",
               "d0_maxvio": "D0 MaxVio", "d0_tv": "D0 marginal TV"}
    adjacent = {(row["run_id"], row["checkpoint_step"]): row["d0_adjacent_flip"]
                for row in tables["intervals"]}
    at_step = dict(columns)
    if any(math.isfinite(value) for value in adjacent.values()):
        at_step["d0_adjacent_flip"] = "D0 adjacent instability"
    states = [dict(row, d0_adjacent_flip=adjacent.get((row["run_id"], row["checkpoint_step"]), math.nan))
              for row in states]
    sets = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
    for dataset, name in sets.items():
        all_rows = [row for row in states if row["dataset"] == dataset]
        model_sizes = sorted({row["n_experts"] for row in all_rows})
        if not model_sizes:
            continue
        horizon = 960 if dataset == "starcoderdata" else 720
        chosen = [row for row in all_rows if row["steps"] == horizon]
        fig, axes = plt.subplots(len(model_sizes), len(at_step), figsize=(19, 2.6*len(model_sizes)),
                                 squeeze=False, constrained_layout=True)
        for size, row_axes in zip(model_sizes, axes):
            by_size = [row for row in chosen if row["n_experts"] == size]
            for (metric, title), ax in zip(at_step.items(), row_axes):
                for boundary in ("warmup_steps", "decay_boundary_step"):
                    values = {int(row[boundary]) for row in by_size if row.get(boundary) is not None}
                    if len(values) == 1:
                        ax.axvline(values.pop(), color=".55", linewidth=.6, linestyle=":")
                for pair in pairs:
                    block = [row for row in by_size
                             if (row["pretrain_optimizer"], row["ft_optimizer"]) == pair]
                    lrs = sorted({row["lr"] for row in block})
                    label = f"{pair[0]}→{pair[1]} " + "/".join(f"{lr:.2g}" for lr in lrs)
                    draw_series(ax, block, "checkpoint_step", metric, label=label, **pair_style(pair))
                ax.set_title(f"E={size} · {title}", fontsize=9)
                ax.set_xlabel("Training step", fontsize=8)
                ax.grid(alpha=.2)
            if row_axes[0].get_legend_handles_labels()[0]:
                row_axes[0].legend(fontsize=6)
        fig.suptitle(f"{name} · {horizon:,}-step selected-LR trajectories · dotted lines show schedule boundaries")
        fig.savefig(out/f"trajectories_{dataset}.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(len(model_sizes), len(columns), figsize=(17, 2.6*len(model_sizes)),
                                 squeeze=False, constrained_layout=True)
        for size, row_axes in zip(model_sizes, axes):
            for (metric, title), ax in zip(columns.items(), row_axes):
                for direction, color in PRETRAIN_COLORS.items():
                    rows = [
                        row for row in tables["mismatch_learning"]
                        if row["dataset"] == dataset and row["n_experts"] == size
                        and row["pretrain_optimizer"] == direction and row["steps"] == horizon
                        and row["all_available_pairs_supported"]
                    ]
                    draw_series(ax, rows, "target", "delta_" + metric, color, direction + " base")
                ax.axhline(0, color=".45", linewidth=.6)
                ax.set_title(f"E={size} · Δ {title}", fontsize=9)
                ax.set_xlabel("Learning at first upward crossing", fontsize=8)
                ax.grid(alpha=.2)
            if len(row_axes[0].lines) > 1:
                row_axes[0].legend(fontsize=7)
        fig.suptitle(f"{name} · {horizon:,} steps · optimizer switch minus match")
        fig.savefig(out/f"paired_learning_{dataset}.png", dpi=150)
        plt.close(fig)

        ep = endpoints(all_rows)
        fig, axes = plt.subplots(len(model_sizes), 3, figsize=(11, 2.7*len(model_sizes)),
                                 squeeze=False, constrained_layout=True)
        for size, row_axes in zip(model_sizes, axes):
            by_size = [row for row in ep if row["n_experts"] == size]
            for metric, ax in zip(("forgetting", "F_route", "d0_flip_rate"), row_axes):
                for pair in pairs:
                    block = [row for row in by_size
                             if (row["pretrain_optimizer"], row["ft_optimizer"]) == pair]
                    draw_series(ax, block, "steps", metric, label=f"{pair[0]}→{pair[1]}", **pair_style(pair))
                ax.set_title(f"E={size} · {columns[metric]}", fontsize=9)
                ax.set_xscale("log")
                horizons = sorted({row["steps"] for row in by_size})
                ax.set_xticks(horizons, [str(step) for step in horizons], fontsize=7)
                ax.minorticks_off()
                ax.grid(alpha=.18)
            if row_axes[0].get_legend_handles_labels()[0]:
                row_axes[0].legend(fontsize=6)
        fig.suptitle(f"{name} · independently decayed selected-LR endpoints")
        fig.savefig(out/f"endpoints_{dataset}.png", dpi=150)
        plt.close(fig)
    plot_displacement_slopes(tables, out, plt)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--intervals", type=Path)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/router_mechanism/current/model"))
    args = parser.parse_args()

    states = [normalize(row) for row in read_csv(args.states)]
    routes = read_csv(args.intervals) if args.intervals else []
    grid = [normalize(row) for row in read_csv(args.grid)] if args.grid else []
    tables = prepare_model_tables(states, routes, grid)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / f"{name}.csv", rows)
    plot_tables(states, tables, args.out)
    print(f"{len(states):,} trajectory rows, {len(routes):,} route-interval rows, "
          f"{len(grid):,} grid endpoints; wrote {len(tables)} tables to {args.out}")


if __name__ == "__main__":
    main()
