"""Merge checked router reductions and summarize per-token/per-expert diagnostics.

One independent CPU task covers each directory e{1,4,8,16}-{dataset}.
From a pinned checkout, choose the expert count and dataset for that task:

    python -m scripts.router_mechanism_tokens --states states.csv \
        --expert-count 4 --dataset wikitext103 --out router-shards/e4-wikitext103

Once the shards finish, merge against the same all-measurement manifest:

    python -m scripts.router_mechanism_route_shards --states states.csv \
        --shards router-shards --out router-combined

Document exposures can be joined with --merge-documents. The document analysis
can also read the separate shards, avoiding a second copy of the same matrices.
Trajectory correlations are descriptive. Each data point represents one
measured state or interval, with token/layer/expert measurements reduced within
that data point. Counts of fitted trajectories are coverage, not inferential n.
Adjusted interval ranks control end step and learning increment. Use the
primary temporal models for adjustment by interval duration and schedule phase.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.cross_sparsity_router import read_csv
from scripts.router_mechanism_model import correlation, ranks, write_csv
from scripts.router_mechanism_tokens import DOC_FIELDS, SPLITS, TABLES, link_states, require


TABLE_KEYS = {
    "coverage": ("state_id", "eval_set"),
    "state": ("state_id", "eval_set"),
    "layer": ("state_id", "eval_set", "layer"),
    "expert": ("state_id", "eval_set", "layer", "expert"),
    "interval": ("state_id", "prev_state_id", "eval_set"),
    "interval_layer": ("state_id", "prev_state_id", "eval_set", "layer"),
    "token": ("state_id", "prev_state_id", "eval_set", "kind", "changed_layers"),
}
INTERVAL_KINDS = ("adjacent_flip", "persistent_nonbase", "return_to_base", "new_displacement", "lateral_flip")
DESIGN = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer")
RUN_KEYS = (*DESIGN, "base_seed", "base_model_sha256", "ft_seed", "steps", "lr", "run_id")
LEVEL_DIAGNOSTICS = ("base_multilayer_fraction", "base_coflip_fraction", "expert_update_base_weighted",
                     "expert_update_exposure_gap", "ft_expert_load_cv", "ft_vs_base_load_tv", "expert_macro_retention")
INTERVAL_DIAGNOSTICS = ("adjacent_multilayer_fraction", "adjacent_coflip_fraction", "persistent_nonbase_fraction",
                        "return_to_base_fraction", "new_displacement_fraction", "lateral_flip_fraction",
                        "adjacent_excess_flip_fraction")


@contextmanager
def open_table(path, mode):
    if path.suffix == ".gz":
        with gzip.open(path, mode+"t", newline="", **({"compresslevel": 3} if mode == "w" else {})) as handle:
            yield handle
    else:
        with path.open(mode, newline="") as handle:
            yield handle


def table_rows(path, fields):
    with open_table(path, "r") as handle:
        reader = csv.DictReader(handle)
        require(tuple(reader.fieldnames or ()) == fields, f"unexpected table schema: {path}")
        for row in reader:
            require(None not in row and None not in row.values(), f"malformed row: {path}")
            yield row


def shard_name(row):
    return f"e{int(row['n_experts'])}-{row['dataset']}"


def expected_intervals(intervals, coverage):
    return {(state, prev, split) for state, predecessors in intervals.items() for prev in predecessors for split in SPLITS
            if int(coverage[state, split]["hard_routes"]) and (not prev or int(coverage[prev, split]["hard_routes"]))}


def merge_tables(states, intervals, directories, out):
    coverage = {}
    split_digests = {}
    actual_layers = defaultdict(set)
    hist_totals = Counter()
    for table, keys in TABLE_KEYS.items():
        filename, fields = TABLES[table]
        want_intervals = expected_intervals(intervals, coverage) if table != "coverage" else set()
        seen = set()
        with open_table(out / filename, "w") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for directory in directories:
                for row in table_rows(directory / filename, fields):
                    ident, split = row["state_id"], row["eval_set"]
                    source = states.get(ident)
                    require(source is not None and shard_name(source) == directory.name and split in SPLITS
                            and all(row[name] == str(source[name]) for name in ("checkpoint_step", "n_experts")),
                            f"route provenance or shard mismatch: {directory}, {ident}, {split}")
                    key = tuple(row[name] for name in keys)
                    require(key not in seen, f"duplicate {table} row: {key}")
                    seen.add(key)
                    if table == "coverage":
                        require(int(row["n_tokens"]) > 0 and int(row["n_layers"]) > 0
                                and row["hard_routes"] in ("0", "1") and int(row["soft_sample"]) >= 0
                                and (split != "D0" or row["hard_routes"] == "1"), f"invalid coverage: {key}")
                        domain = "D0" if split == "D0" else source["dataset"]
                        digest = row["doc_identity"]
                        require(len(digest) == 64 and split_digests.setdefault(domain, digest) == digest,
                                f"ordered validation documents differ across {domain} shards: {key}")
                        coverage[key] = row
                    else:
                        reference = coverage[ident, split]
                        require(all(row[name] == reference[name] for name in ("n_tokens", "n_layers")),
                                f"table disagrees with route coverage: {table}, {key}")
                    if table.startswith("interval"):
                        prev = row["prev_state_id"]
                        require((ident, prev, split) in want_intervals and int(row["prev_step"]) == intervals[ident][prev],
                                f"unknown or misaligned interval: {key}")
                    if table == "layer":
                        actual_layers[ident, split].add(row["layer"])
                    if table in ("expert", "interval_layer"):
                        require(row["layer"] in actual_layers[ident, split], f"unknown router layer: {key}")
                    if table == "expert":
                        require(0 <= int(row["expert"]) < int(row["n_experts"]), f"unknown expert: {key}")
                    if table == "token":
                        prev, kind, k = row["prev_state_id"], row["kind"], int(row["changed_layers"])
                        if kind == "base_displacement":
                            valid_event = not prev and reference["hard_routes"] == "1"
                        else:
                            valid_event = kind in INTERVAL_KINDS and (ident, prev, split) in want_intervals
                        count = int(row["token_count"])
                        require(valid_event and 0 <= k <= int(row["n_layers"]) and 0 <= count <= int(row["n_tokens"]),
                                f"invalid token histogram: {key}")
                        hist_totals[key[:-1]] += count
                    writer.writerow(row)
        if table in ("coverage", "state"):
            expected = len(states)*len(SPLITS)
        elif table == "layer":
            expected = sum(int(r["n_layers"]) for r in coverage.values())
            require(all(len(actual_layers[key]) == int(row["n_layers"]) for key, row in coverage.items()),
                    "router layer coverage differs across tables")
        elif table == "expert":
            expected = sum(int(r["n_layers"])*int(r["n_experts"]) for r in coverage.values())
        elif table == "interval":
            expected = len(want_intervals)
        elif table == "interval_layer":
            expected = sum(int(coverage[state, split]["n_layers"]) for state, _, split in want_intervals)
        else:
            expected = (sum(1+int(r["n_layers"]) for r in coverage.values() if r["hard_routes"] == "1")
                        + len(INTERVAL_KINDS)*sum(1+int(coverage[state, split]["n_layers"])
                                                  for state, _, split in want_intervals))
        require(len(seen) == expected, f"incomplete {table} table: {len(seen)} rows, expected {expected}")
    for (state, split), header in coverage.items():
        if header["hard_routes"] == "1":
            require(hist_totals[state, "", split, "base_displacement"] == int(header["n_tokens"]),
                    f"base token histogram does not conserve scored tokens: {state}, {split}")
    for state, prev, split in want_intervals:
        for kind in INTERVAL_KINDS:
            require(hist_totals[state, prev, split, kind] == int(coverage[state, split]["n_tokens"]),
                    f"interval token histogram does not conserve scored tokens: {state}, {prev}, {split}, {kind}")
    return coverage


def merge_documents(states, intervals, directories, coverage, out):
    expected_fields = ("state_ids", "interval_state_ids", "interval_prev_state_ids", "doc_counts", "doc_rows",
                       "doc_identity", "adjacent_flip", *DOC_FIELDS)
    expected_intervals = {(state, prev) for state, previous in intervals.items() for prev in previous}
    state_ids, interval_ids, seen_states, seen_intervals = [], [], set(), set()
    reference, arrays = None, None
    for directory in directories:
        path = directory / "document_router.npz"
        with np.load(path, allow_pickle=False) as shard:
            require(set(shard.files) == set(expected_fields), f"unexpected document bundle schema: {path}")
            docs = {name: shard[name] for name in ("doc_counts", "doc_rows", "doc_identity")}
            n_docs = len(docs["doc_counts"])
            if reference is None:
                reference = docs
                arrays = {name: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.float32,
                                                             shape=(len(states), n_docs)) for name in DOC_FIELDS}
                arrays["adjacent_flip"] = np.lib.format.open_memmap(out / "adjacent_flip.npy", mode="w+", dtype=np.float32,
                                                                  shape=(len(expected_intervals), n_docs))
            require(all(np.array_equal(reference[name], docs[name]) for name in docs), f"D0 document axis differs: {path}")
            ids = shard["state_ids"].tolist()
            pairs = list(zip(shard["interval_state_ids"].tolist(), shard["interval_prev_state_ids"].tolist(), strict=True))
            require(len(set(ids)) == len(ids) and not seen_states.intersection(ids)
                    and all(state in states and shard_name(states[state]) == directory.name
                            and coverage[state, "D0"]["doc_identity"] == docs["doc_identity"].item() for state in ids),
                    f"duplicate or unrecognized D0 document state: {path}")
            require(len(set(pairs)) == len(pairs) and not seen_intervals.intersection(pairs)
                    and set(pairs) <= expected_intervals and {cur for cur, _ in pairs} == set(ids),
                    f"duplicate or unrecognized D0 document interval: {path}")
            for name, matrix in arrays.items():
                values = shard[name]
                start, count = (len(interval_ids), len(pairs)) if name == "adjacent_flip" else (len(state_ids), len(ids))
                require(values.shape == (count, n_docs) and values.dtype == np.float32,
                        f"document metric shape or precision differs: {path}, {name}")
                matrix[start:start+count] = values
            state_ids.extend(ids)
            seen_states.update(ids)
            interval_ids.extend(pairs)
            seen_intervals.update(pairs)
    require(seen_states == set(states) and seen_intervals == expected_intervals, "incomplete D0 document shard coverage")
    np.savez_compressed(out / "document_router.npz", state_ids=np.asarray(state_ids),
                        interval_state_ids=np.asarray([cur for cur, _ in interval_ids]),
                        interval_prev_state_ids=np.asarray([prev for _, prev in interval_ids]), **reference, **arrays)


def number(value):
    return float(value) if value else float("nan")


def table(directory, key):
    name, fields = TABLES[key]
    return table_rows(directory / name, fields)


def expert_layer(rows):
    n_experts = len(rows)
    base_share = np.asarray([float(r["base_load"]) for r in rows])
    training_share = np.asarray([float(r["cumulative_ft_share"]) for r in rows])
    weight_update = np.asarray([float(r["relative_weight_update"]) for r in rows])
    retention = np.asarray([number(r["retention_fraction"]) for r in rows])
    defined = np.isfinite(retention)
    return {"expert_update_base_weighted": float(base_share @ weight_update),
            "expert_update_exposure_gap": float(base_share @ weight_update - weight_update.mean()),
            "ft_expert_load_cv": float(np.sqrt(np.mean((n_experts*training_share-1)**2))),
            "ft_vs_base_load_tv": float(.5*np.abs(training_share-base_share).sum()),
            "expert_macro_retention": float(retention[defined].mean()) if defined.any() else float("nan")}


def expert_summary(directory):
    # Input is streamed in complete state/split/layer groups from each shard.
    layer_stats = defaultdict(list)
    seen = set()

    def keys(row):
        return row["state_id"], row["eval_set"], row["layer"]

    for key, rows in groupby(table(directory, "expert"), keys):
        require(key not in seen, f"noncontiguous expert layer group: {key}")
        seen.add(key)
        layer_stats[key[:2]].append(expert_layer(list(rows)))
    return {key: {metric: float(np.mean([row[metric] for row in layers])) for metric in layers[0]}
            for key, layers in layer_stats.items()}


def read_diagnostics(directory):
    state = {(r["state_id"], r["eval_set"]): {"base_coflip_fraction": number(r["base_coflip_fraction"])}
             for r in table(directory, "state")}
    interval = {(r["state_id"], r["prev_state_id"], r["eval_set"]):
                {name: number(r[name]) for name in INTERVAL_DIAGNOSTICS if name in r}
                for r in table(directory, "interval")}
    for key, metrics in expert_summary(directory).items():
        state[key].update(metrics)
    for row in table(directory, "token"):
        kind, k = row["kind"], int(row["changed_layers"])
        if kind not in ("base_displacement", "adjacent_flip"):
            continue
        ident, split = row["state_id"], row["eval_set"]
        if kind == "base_displacement":
            group, name = state[ident, split], "base_multilayer_fraction"
        else:
            group, name = interval[ident, row["prev_state_id"], split], "adjacent_multilayer_fraction"
        group.setdefault(name, 0.)
        if k >= 2:
            group[name] += int(row["token_count"])/int(row["n_tokens"])
    return state, interval


def trajectory_correlation(rows, metric, outcome, incremental):
    """Raw Spearman plus correlation of ranks after measured-progress controls."""
    fields = (metric, outcome, "time", "progress")
    data = np.asarray([[row.get(name, np.nan) for name in fields] for row in rows], dtype=np.float64).reshape(-1, len(fields))
    data = data[np.isfinite(data).all(axis=1)]
    n = len(data)
    if n < 5:
        return None
    ranked = np.column_stack([ranks(values) for values in data.T])
    spearman = correlation(ranked[:, 0], ranked[:, 1])
    if not np.isfinite(spearman):
        return None
    # Level correlations control log training step and accumulated learning.
    # Increment correlations control interval end step and learning increment.
    controls = np.column_stack([np.ones(n), ranked[:, 2:]])
    fit, _, rank, _ = np.linalg.lstsq(controls, ranked[:, :2], rcond=None)
    residuals = ranked[:, :2] - controls @ fit
    adjusted = (correlation(residuals[:, 0], residuals[:, 1])
                if n-rank >= 4 and np.all(np.linalg.norm(residuals, axis=0) > 1e-8) else float("nan"))
    return {"n_measurements": n, "incremental": int(incremental), "spearman": spearman,
            "progress_adjusted_rank_correlation": adjusted}


def diagnostics(rows, states, out):
    point_stats, interval_stats = read_diagnostics(out)
    state_rows = []
    metadata_keys = (*DESIGN, "base_seed", "ft_seed", "base_model_sha256", "lr", "checkpoint_step",
                     "learning", "forgetting", "F_route", "F_fixed")
    for (state_id, split), values in point_stats.items():
        state_rows.append({"state_id": state_id, "eval_set": split,
                           **{key: states[state_id][key] for key in metadata_keys}, **values})
    write_csv(out / "router_state_diagnostics.csv", state_rows)

    runs = defaultdict(list)
    for row in rows:
        runs[tuple(row[key] for key in RUN_KEYS)].append(row)
    fits = []
    outcomes = ("forgetting", "F_route", "F_fixed")
    for run, history in runs.items():
        history = sorted(history, key=lambda row: int(row["checkpoint_step"]))
        points = {row["state_id"]: row for row in history}
        for split in SPLITS:
            levels, increments = [], []
            for row in history:
                ident, prev = row["state_id"], row["prev_state_id"]
                time = int(row["checkpoint_step"])
                levels.append({**point_stats[ident, split], **{key: float(row[key]) for key in outcomes},
                               "time": time, "progress": float(row["learning"])})
                if prev and (ident, prev, split) in interval_stats:
                    changes = {key: float(row[key])-float(points[prev][key]) for key in (*outcomes, "learning")}
                    increments.append({**interval_stats[ident, prev, split], **changes,
                                       "time": time, "progress": changes["learning"]})
            for is_interval, series, metrics in ((False, levels, LEVEL_DIAGNOSTICS),
                                                 (True, increments, INTERVAL_DIAGNOSTICS)):
                for metric in metrics:
                    for outcome in outcomes:
                        fit = trajectory_correlation(series, metric, outcome, is_interval)
                        if fit is not None:
                            fits.append({**dict(zip(RUN_KEYS, run)), "eval_set": split, "metric": metric,
                                         "outcome": outcome, **fit})
    stats = ("spearman", "progress_adjusted_rank_correlation")
    group_fields = (*DESIGN, "base_seed", "base_model_sha256", "steps", "eval_set", "incremental", "metric", "outcome")
    write_csv(out / "router_trajectory_diagnostics.csv", fits,
              columns=(*RUN_KEYS, "eval_set", "incremental", "metric", "outcome", "n_measurements", *stats))
    groups = defaultdict(list)
    for fit in fits:
        groups[tuple(fit[key] for key in group_fields)].append(fit)
    summary = []
    for group, fits in groups.items():
        for stat in stats:
            values = [fit[stat] for fit in fits if np.isfinite(fit[stat])]
            if values:
                summary.append({**dict(zip(group_fields, group)), "correlation": stat, "n_trajectories": len(values),
                                "median": float(np.median(values)), "min": min(values), "max": max(values),
                                "n_positive": sum(x > 0 for x in values), "n_negative": sum(x < 0 for x in values)})
    write_csv(out / "router_trajectory_diagnostic_summary.csv", summary,
              columns=(*group_fields, "correlation", "n_trajectories", "median", "min", "max", "n_positive", "n_negative"))


def combine(rows, shards, output, include_documents=False, include_diagnostics=True):
    states, intervals = link_states(rows)
    require(states, "no states to merge")
    directories = [shards / name for name in sorted({shard_name(row) for row in states.values()})]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".route-shard-merge-", dir=output) as tmp:
        tmp = Path(tmp)
        coverage = merge_tables(states, intervals, directories, tmp)
        if include_documents:
            merge_documents(states, intervals, directories, coverage, tmp)
        if include_diagnostics:
            diagnostics(rows, states, tmp)
        for file in tmp.iterdir():
            if file.suffix != ".npy":
                file.replace(output / file.name)
    print(f"Merged {len(directories)} shards covering {len(states)} physical routing states", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--merge-documents", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    combine(read_csv(args.states), args.shards, args.out,
            include_documents=args.merge_documents, include_diagnostics=not args.tables_only)


if __name__ == "__main__":
    main()
