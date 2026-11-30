"""Export audited adjacent route measurements with their branch provenance.

    python -m scripts.router_mechanism_interval_export \
        --states selected/states.csv --routes combined/all \
        --out results/router_mechanism/current/adjacent/interval_measurements.csv.gz

Each row describes a selected run's measured interval on one validation set.
Use (physical_interval_id, eval_set) to count distinct saved intervals.
A blank prev_state_id identifies the pretrained checkpoint at step zero, whose
identity is in the base fields. Checkpoints sample the route at both ends of
the interval. Routes may change unobserved between the two measurements.
The *_fraction fields average the event over scored positions and layers.
The *_any_layer_fraction fields count each position with any such event once.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from io import TextIOWrapper
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.cross_sparsity_router import read_csv
from scripts.router_mechanism_route_shards import INTERVAL_KINDS, expected_intervals, table
from scripts.router_mechanism_tokens import SPLITS, link_states, require


RUN_FIELDS = ("dataset", "n_experts", "base_checkpoint_run", "base_checkpoint_step", "base_model_sha256", "base_seed",
              "pretrain_optimizer", "ft_optimizer", "ft_seed", "lr", "run_id", "cohort")
INTERVAL_FIELDS = ("prev_step", "checkpoint_step", "interval_steps", "interval_phase", "prev_state_id", "state_id")
EVENT_FIELDS = tuple(field for kind in INTERVAL_KINDS for field in (f"{kind}_fraction", f"{kind}_any_layer_fraction"))
FIELDS = (*RUN_FIELDS, "horizon_steps", *INTERVAL_FIELDS, "physical_interval_id", "n_branch_refs", "eval_set",
          "status", "n_scored_tokens", "n_layers", *EVENT_FIELDS)


def index(rows, names):
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in names)
        require(key not in indexed, f"duplicate saved row: {key}")
        indexed[key] = row
    return indexed


def measure_histograms(rows, intervals):
    histograms = defaultdict(dict)
    for row in rows:
        kind = row["kind"]
        if kind not in INTERVAL_KINDS:
            continue
        key = row["state_id"], row["prev_state_id"], row["eval_set"]
        require(key in intervals, f"histogram has no measured interval: {key}")
        interval = intervals[key]
        require(all(row[name] == interval[name] for name in ("n_tokens", "n_layers", "n_experts", "checkpoint_step")),
                f"histogram metadata differs from interval: {key}")
        histogram = histograms[key, kind]
        layers, count = int(row["changed_layers"]), int(row["token_count"])
        require(layers not in histogram and 0 <= layers <= int(row["n_layers"]) and count >= 0,
                f"invalid histogram bin: {key}, {kind}, {layers}")
        histogram[layers] = count

    measures = {}
    for key, row in intervals.items():
        n_tokens, n_layers = int(row["n_tokens"]), int(row["n_layers"])
        require(n_tokens > 0 and n_layers > 0, f"empty measured interval: {key}")
        values = {}
        for kind in INTERVAL_KINDS:
            histogram = histograms[key, kind]
            require(len(histogram) == n_layers+1 and sum(histogram.values()) == n_tokens,
                    f"histogram bins or scored token count differ: {key}, {kind}")
            metric = f"{kind}_fraction"
            mean_flip = sum(k*n for k, n in histogram.items())/(n_tokens*n_layers)
            require(math.isclose(float(row[metric]), mean_flip, rel_tol=0, abs_tol=1e-12),
                    f"histogram and saved layer-average fraction disagree: {key}, {kind}")
            values[metric] = row[metric]
            values[f"{kind}_any_layer_fraction"] = (n_tokens-histogram[0])/n_tokens
        partition = sum(float(values[f"{kind}_fraction"]) for kind in ("return_to_base", "new_displacement", "lateral_flip"))
        require(math.isclose(float(values["adjacent_flip_fraction"]), partition, rel_tol=0, abs_tol=1e-12),
                f"adjacent event fractions do not conserve routed changes: {key}")
        measures[key] = values
    return measures


def validate_branch_order(references):
    branches = defaultdict(list)
    for ref in references:
        branches[ref["run_id"]].append(ref)
    for run, points in branches.items():
        prior = "", 0
        for ref in sorted(points, key=lambda p: int(p["checkpoint_step"])):
            require((ref["prev_state_id"], int(ref["prev_step"])) == prior,
                    f"interval predecessor is not the immediately preceding branch measurement: {run}, {ref['state_id']}")
            prior = ref["state_id"], int(ref["checkpoint_step"])


def export_rows(references, route_rows, coverage_rows, histograms):
    states, predecessors = link_states(references)
    validate_branch_order(references)
    branch_counts = Counter((row["state_id"], row["prev_state_id"]) for row in references)
    coverage = index(coverage_rows, ("state_id", "eval_set"))
    intervals = index(route_rows, ("state_id", "prev_state_id", "eval_set"))
    require(set(coverage) == {(state, split) for state in states for split in SPLITS}, "manifest and route coverage differ")
    require(all(row["hard_routes"] in ("0", "1") and (key[1] != "D0" or row["hard_routes"] == "1")
                for key, row in coverage.items()), "invalid route coverage flag")
    require(set(intervals) == expected_intervals(predecessors, coverage), "manifest and measured intervals differ")
    measures = measure_histograms(histograms, intervals)
    rows = []
    for ref in references:
        ident, prev = ref["state_id"], ref["prev_state_id"]
        step, prev_step = int(ref["checkpoint_step"]), int(ref["prev_step"])
        require(step-prev_step == int(ref["interval_steps"]) and step <= int(ref["steps"]),
                f"invalid manifest interval length: {ident}, {prev}")
        for split in SPLITS:
            key = ident, prev, split
            cov, measured = coverage[ident, split], intervals.get(key)
            shared = ("n_experts", "checkpoint_step")
            require(all(cov[name] == ref[name] for name in shared), f"route coverage provenance differs: {key}")
            values = measures.get(key, {})
            status = "unavailable"
            if measured is not None:
                require(measured["prev_step"] == ref["prev_step"]
                        and all(measured[name] == cov[name] for name in (*shared, "n_tokens", "n_layers")),
                        f"measured interval provenance differs: {key}")
                status = "measured"
                if int(ref["n_experts"]) == 1:
                    require(not any(float(v) for v in values.values()), f"dense route events must be structural zero: {key}")
                    status = "structural_zero"
            rows.append({**{name: ref[name] for name in (*RUN_FIELDS, *INTERVAL_FIELDS)}, "horizon_steps": ref["steps"],
                         "physical_interval_id": f"{prev or 'base'}/{ident}", "n_branch_refs": branch_counts[ident, prev],
                         "eval_set": split, "status": status, "n_scored_tokens": cov["n_tokens"],
                         "n_layers": cov["n_layers"], **values})
    return rows


def sort_key(row):
    return (row["dataset"], int(row["n_experts"]), int(row["base_seed"]), row["pretrain_optimizer"], row["ft_optimizer"],
            int(row["horizon_steps"]), int(row["ft_seed"]), float(row["lr"]), int(row["checkpoint_step"]), row["eval_set"])


def write_measurements(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        stage = Path(temporary) / path.name
        with stage.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as compressed:
            with TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(sorted(rows, key=sort_key))
        stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = export_rows(read_csv(args.states), table(args.routes, "interval"), table(args.routes, "coverage"),
                       table(args.routes, "token"))
    write_measurements(args.out, rows)
    unique = Counter((split, status) for _, split, status in
                     {(r["physical_interval_id"], r["eval_set"], r["status"]) for r in rows})
    print(f"{len(rows)} branch/interval/split references; unique physical intervals by split and status: {dict(sorted(unique.items()))}")


if __name__ == "__main__":
    main()
