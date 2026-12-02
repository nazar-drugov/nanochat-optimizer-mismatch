"""Combine finalized endpoint-only evidence and matched-learning summaries.

    python -m scripts.endpoint_evidence
    python -m scripts.endpoint_evidence --include-dec1
    python -m scripts.endpoint_evidence --include-dec2

The default reproduces the November 30 cohort; --include-dec1 adds only
the finalized E1/E4 WikiText and E16 StarCoderData long-horizon milestones.
--include-dec2 includes those milestones and the final E16 WikiText pilot.

All inputs are tracked endpoint exports derived from completed LR sweeps. No
intermediate checkpoints, provisional winners or retraining are involved.
The checkpoint registry verifies selected-run identity and base model pins.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scripts.export_finetune_sparsity import EXTRA, HORIZONS
from scripts.finetune_validation_trajectories import ENDPOINT_FIELDS
from scripts.matched_learning import (
    Cohort, Comparison, Curve, FT_SEEDS, PRE, analyze, support, vertex, write_csv,
)
from scripts.cross_sparsity_endpoints import equality_minimum


EXPERTS = (1, 4, 8, 16)
LONG_HORIZONS = {d: (*h, 1920, 3200) for d, h in HORIZONS.items()}
TARGETS = {"starcoderdata": 1.50, "wikitext103": 0.25}
SOURCE_PATHS = (
    "results/cross_sparsity/selected_endpoints.csv",
    "results/sparsity_long_starcoderdata_e1_e4/selected_endpoints.csv",
    "results/e8/finetune_endpoint_runs.csv",
    "results/checkpoint_registry/runs.csv",
)
DEC1_EXTENSION_SPECS = (
    ("results/sparsity_long_wikitext_e1/selected_endpoints.csv", "wikitext103", (1,)),
    ("results/sparsity_long_wikitext_e4/selected_endpoints.csv", "wikitext103", (4,)),
    ("results/sparsity_long_starcoderdata_e16/selected_endpoints.csv", "starcoderdata", (16,)),
)
DEC2_EXTENSION_SPECS = (*DEC1_EXTENSION_SPECS,
    ("results/sparsity_long_wikitext_e16/selected_endpoints.csv", "wikitext103", (16,)),
)
KEY_FIELDS = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "steps", "base_seed", "ft_seed")
NUMERIC = ("lr", "learning", "forgetting", "loss_d0", "loss_d1", "base_loss_d0", "base_loss_d1")
FIELDS = (*EXTRA, *ENDPOINT_FIELDS)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def normalize(row):
    row = dict(row)
    for field in ("n_experts", "steps", "base_seed", "ft_seed", "base_checkpoint_step"):
        if field in row:
            row[field] = int(row[field])
    for field in NUMERIC:
        if field in row:
            row[field] = float(row[field])
    return row


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=0)


def check_duplicate(a, b):
    check(key(a) == key(b) and a["source_run"] == b["source_run"], "duplicate endpoint identity differs")
    for field in NUMERIC:
        check(close(a[field], b[field]), f"duplicate endpoint {field} differs: {key(a)}")


def registry_lookup(rows):
    lookup = defaultdict(list)
    for row in rows:
        if row["validity"] == "valid" and row["status"] == "completed":
            lookup[row["run_dir"]].append(row)
            if row["stage"] == "finetune_main_reused_nazar":
                # Exactly the historical valid 720-step E8 WikiText reuse. Preserve
                # its originally exported HGO staging alias in the report source.
                tail = str(Path(row["run_dir"]).relative_to("/orcd/scratch/orcd/010/ndrugov/finetune_pilot"))
                alias = "/orcd/scratch/orcd/014/hgo/public/nanochat-optimizer-mismatch/analysis/staging_nazar_wt/" + tail
                lookup[alias].append(row)
    return lookup


def verify_pin(row, registry):
    records = registry[row["source_run"]]
    check(len(records) == 1, f"endpoint is absent/ambiguous in valid completed registry: {row['source_run']}")
    record = records[0]
    for field in ("dataset", "pretrain_optimizer", "ft_optimizer"):
        check(record[field] == row[field], f"registry {field} identity differs: {key(row)}")
    for field in ("n_experts", "base_seed", "ft_seed"):
        check(int(record[field]) == row[field], f"registry {field} differs: {key(row)}")
    check(int(record["length_steps"]) == int(record["steps_completed"]) == row["steps"]
          and float(record["lr"]) == row["lr"], f"registry LR/horizon differs: {key(row)}")
    pin = {"base_checkpoint_step": int(record["base_checkpoint_step"]),
           "base_checkpoint_run": Path(record["base_model_path"]).parent.name,
           "base_model_sha256": record["base_model_sha256"]}
    check(pin["base_checkpoint_step"] == 11445 and len(pin["base_model_sha256"]) == 64,
          f"missing base pin: {key(row)}")
    for field, value in pin.items():
        check(field not in row or row[field] == value, f"recorded {field} conflicts: {key(row)}")
    row.update(pin)
    return row


def merge_endpoints(original, extension, e8, registry, *, additional_extensions=()):
    valid = registry_lookup(registry)
    prior = {key(r): r for r in map(normalize, original)}
    check(len(original) == len(prior) == 288, "common three-horizon pilot must have 288 unique rows")
    merged = {k: verify_pin(r.copy(), valid) for k, r in prior.items()}
    seen_e8 = set()
    duplicates_e8 = 0
    long_pairs = set()
    for dataset, experts, records in (("starcoderdata", (1, 4), extension), *additional_extensions):
        seen_extension = set()
        duplicates_extension = 0
        check(dataset in HORIZONS and set(experts) <= set(EXPERTS) - {8}, "invalid extension cohort")
        for E in experts:
            check((dataset, E) not in long_pairs, "duplicate long-pilot extension cohort")
            long_pairs.add((dataset, E))
        for raw in records:
            row = normalize(dict(raw, dataset=dataset, base_seed=42, source="pilot_seed42_long"))
            row.update(base_loss_d0=row["loss_d0"] - row["forgetting"],
                       base_loss_d1=row["loss_d1"] + row["learning"])
            k = key(row)
            check(k not in seen_extension and row["n_experts"] in experts,
                  "invalid or duplicate extension key")
            seen_extension.add(k)
            row = verify_pin(row, valid)
            if row["steps"] in HORIZONS[dataset]:
                check(raw["scope"] == "original" and k in prior, "short extension record not an original selected endpoint")
                check_duplicate(prior[k], row)
                duplicates_extension += 1
            else:
                check(raw["scope"] == "extension" and row["steps"] in (1920, 3200) and k not in merged,
                      "new extension endpoint has invalid scope/horizon/key")
                merged[k] = row
        n_cells = len(experts) * len(PRE)**2 * len(FT_SEEDS)
        expected_keys = {(dataset, E, pre, ft, t, 42, seed)
                         for E, pre, ft, t, seed in itertools.product(experts, PRE, PRE, LONG_HORIZONS[dataset], FT_SEEDS)}
        check(seen_extension == expected_keys and len(records) == n_cells * 5 and duplicates_extension == n_cells * 3,
              f"incomplete original and extended endpoint coverage in {dataset} E{experts}")
    for raw in e8:
        row = verify_pin(normalize(dict(raw, n_experts=8)), valid)
        k = key(row)
        check(k not in seen_e8, "duplicate E8 endpoint")
        seen_e8.add(k)
        if k in prior:
            check_duplicate(prior[k], row)
            check(all(prior[k][f] == row[f] for f in EXTRA), "E8 cross-export base pin mismatch")
            duplicates_e8 += 1
        else:
            check(k not in merged, "duplicate non-E8 endpoint")
            merged[k] = row
    check(len(e8) == len(seen_e8) == 312 and duplicates_e8 == 72, "unexpected E8 source coverage")
    expected = {
        (dataset, E, pre, ft, step, base, seed)
        for dataset, E, pre, ft in itertools.product(HORIZONS, EXPERTS, PRE, PRE)
        for base in ((42, 43, 44) if E == 8 else (42,))
        for step in (LONG_HORIZONS[dataset] if
                     (dataset, E) in long_pairs or
                     (E == 8 and (dataset == "starcoderdata" or base == 42)) else HORIZONS[dataset])
        for seed in FT_SEEDS
    }
    check(merged.keys() == expected and len(merged) == 528 + 24 * len(long_pairs), "merged endpoint coverage differs from complete selected grid")
    baseline, basepins = {}, {}
    for row in merged.values():
        check(all(math.isfinite(row[f]) for f in NUMERIC) and row["lr"] > 0, "nonfinite endpoint values")
        check(close(row["loss_d0"] - row["base_loss_d0"], row["forgetting"]) and
              close(row["base_loss_d1"] - row["loss_d1"], row["learning"]), "endpoint loss change differs")
        base = (row["n_experts"], row["pretrain_optimizer"], row["base_seed"])
        p = tuple(row[f] for f in EXTRA)
        check(basepins.setdefault(base, p) == p, "inconsistent base pin across datasets")
        for k, v in ((base + ("D0",), row["base_loss_d0"]),
                     (base + (row["dataset"], "D1"), row["base_loss_d1"])):
            check(close(baseline.setdefault(k, v), v), "inconsistent pretrained baseline")
    return [{f: merged[k][f] for f in FIELDS} for k in sorted(merged)]


def balanced_values(rows, field):
    """Three seeds conditional on base 42, or three means of three FT seeds."""
    by_base = defaultdict(list)
    for row in rows:
        by_base[row["base_seed"]].append(row)
    check(set(by_base) in ({42}, {42, 43, 44}), "incomplete pretraining-seed coverage")
    check(all(len(v) == 3 and {r["ft_seed"] for r in v} == set(FT_SEEDS) for v in by_base.values()),
          "incomplete or duplicate fine-tuning seeds")
    if len(by_base) == 1:
        return [r[field] for r in by_base[42]]
    return [mean(r[field] for r in v) for _, v in sorted(by_base.items())]


def endpoint_summaries(rows):
    out = []
    for cohort in ("seed42", "e8_three_bases"):
        groups = defaultdict(list)
        for r in rows:
            if cohort == "seed42" and r["base_seed"] != 42:
                continue
            if cohort == "e8_three_bases" and (r["n_experts"] != 8 or
                    (r["dataset"] == "wikitext103" and r["steps"] not in HORIZONS[r["dataset"]])):
                continue
            groups[tuple(r[k] for k in KEY_FIELDS[:-2])].append(r)
        for identity, members in sorted(groups.items()):
            lr = {r["lr"] for r in members}
            check(len(lr) == 1, f"selected LR differs across seed repeats: {identity}")
            row = dict(cohort=cohort, **dict(zip(KEY_FIELDS[:-2], identity)),
                       n_base_seeds=1 if cohort == "seed42" else 3, n_ft_seeds=3,
                       n_runs=len(members), lr=lr.pop(),
                       sd_unit="FT seeds" if cohort == "seed42" else "pretraining-seed means")
            check(row["n_runs"] == row["n_base_seeds"] * 3, "endpoint summary cohort is incomplete")
            for field in ("learning", "forgetting", "loss_d0", "loss_d1"):
                vals = balanced_values(members, field)
                row.update({"mean_" + field: mean(vals), "sd_" + field: stdev(vals)})
            out.append(row)
    return out


def comparison(rows, dataset, E, cohort):
    if cohort == "e8_three_bases":
        check(E == 8, "three-base cohort applies only to E8")
        bases = (42, 43, 44)
        horizons = LONG_HORIZONS[dataset] if dataset == "starcoderdata" else HORIZONS[dataset]
    else:
        bases = (42,)
        horizons = HORIZONS[dataset] if cohort == "common_seed42" else tuple(sorted(
            {r["steps"] for r in rows if r["dataset"] == dataset and r["n_experts"] == E and r["base_seed"] == 42}))
    members = defaultdict(list)
    for r in rows:
        if r["dataset"] == dataset and r["n_experts"] == E and r["base_seed"] in bases and r["steps"] in horizons:
            members[tuple(r[k] for k in ("pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed"))].append(vertex(r, "endpoint"))
    keys = set(itertools.product(PRE, PRE, bases, FT_SEEDS))
    check(members.keys() == keys, "incomplete matched learning cohort")
    curves = []
    for identity, points in sorted(members.items()):
        points = tuple(sorted(points, key=lambda p: p.axis))
        check(tuple(p.axis for p in points) == horizons, "inconsistent matched-learning horizon coverage")
        curves.append(Curve(*identity, points))
    return Comparison(Cohort(dataset, cohort, bases, horizons), "endpoint", None, tuple(curves))


def matched_tables(rows):
    selections, pairs, cells, limits = [], [], [], []
    for cohort, dataset, E in itertools.product(("common_seed42", "all_available_seed42", "e8_three_bases"), HORIZONS, EXPERTS):
        if cohort == "e8_three_bases" and E != 8:
            continue
        c = comparison(rows, dataset, E, cohort)
        target = TARGETS[dataset]
        low, high = support(c)
        check(low <= target <= high, f"unsupported endpoint target: {cohort}, E{E}, {dataset}")
        summaries, per_seed, chosen = analyze(c, target, details=True)
        selections.extend(dict(n_experts=E, **r) for r in chosen)
        pairs.extend(dict(n_experts=E, **r) for r in per_seed)
        limits.append(dict(cohort=cohort, dataset=dataset, n_experts=E, target_learning=target,
                           support_min=low, support_max=high, horizons=",".join(map(str, c.cohort.horizons))))
        for pre, ft in itertools.product(PRE, PRE):
            selected = [r for r in chosen if r["pretrain_optimizer"] == pre and r["ft_optimizer"] == ft]
            vals = balanced_values(selected, "forgetting")
            achieved = balanced_values(selected, "actual_learning")
            equality = []
            for curve in c.curves:
                if curve.pretrain == pre and curve.ft == ft:
                    equality.append(dict(base_seed=curve.base_seed, ft_seed=curve.ft_seed,
                                         forgetting=equality_minimum(curve.points, target),
                                         measured=min(p.forgetting for p in curve.points if p.learning >= target)))
            cells.append(dict(cohort=cohort, dataset=dataset, n_experts=E, pretrain_optimizer=pre, ft_optimizer=ft,
                              target_learning=target, mean_forgetting=mean(vals), sd_forgetting=stdev(vals),
                              mean_achieved_learning=mean(achieved), n_above_target=sum(r["actual_learning"] > target for r in selected),
                              n_base_seeds=len(c.cohort.bases), n_ft_seeds=3, n_runs=len(selected),
                              equality_mean_forgetting=mean(balanced_values(equality, "forgetting")),
                              measured_only_mean_forgetting=mean(balanced_values(equality, "measured")),
                              sd_unit="FT seeds" if len(c.cohort.bases) == 1 else "pretraining-seed means"))
    return cells, selections, pairs, limits


def run(root, output, *, include_dec1=False, include_dec2=False):
    paths = [root / name for name in SOURCE_PATHS]
    specs = DEC2_EXTENSION_SPECS if include_dec2 else DEC1_EXTENSION_SPECS if include_dec1 else ()
    additional = [(dataset, experts, load_csv(root / name)) for name, dataset, experts in specs]
    rows = merge_endpoints(*(load_csv(p) for p in paths), additional_extensions=additional)
    summaries = endpoint_summaries(rows)
    cells, selections, pairs, support_rows = matched_tables(rows)
    check(len(rows) == 576 + 24 * len(specs) and len(summaries) == 160 + 8 * len(specs)
          and len(cells) == 72 and len(selections) == 264, "unexpected final summary row counts")
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("selected_endpoints", rows), ("endpoint_summary", summaries),
                         ("matched_cells", cells), ("matched_selections", selections),
                         ("matched_per_seed", pairs), ("matched_support", support_rows)):
        write_csv(output / (name + ".csv"), values)
    sources = (*SOURCE_PATHS, *(spec[0] for spec in specs))
    if include_dec2:
        coverage_note = "All E1/E4/E16 five-horizon seed42 pilots complete in both corpora."
    elif include_dec1:
        coverage_note = "E1/E4 both-corpus extensions and E16 StarCoderData complete; E16 WikiText only original horizons."
    else:
        coverage_note = "E1/E4 long StarCoderData complete; E16 only original horizons."
    (output / "metadata.json").write_text(json.dumps({
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources},
        "targets": TARGETS, "n_unique_endpoints": len(rows), "n_seed42_endpoints": sum(r["base_seed"] == 42 for r in rows),
        "note": f"Final horizon endpoint evidence only; {coverage_note} All E8 replicated horizons complete (SC five; WT three). E8 WikiText long seed42 separate. Priors exact-duplicate verified on same key, source and numeric values; only distinct extensions merged. SD of three FT seeds conditional on base42 or SD of three base means.",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-dec1", action="store_true", help="Include the finalized December 1 extensions")
    parser.add_argument("--include-dec2", action="store_true", help="Include all finalized December 1 and 2 extensions")
    args = parser.parse_args()
    date = "20261202" if args.include_dec2 else "20261201" if args.include_dec1 else "20261130"
    output = args.output or Path(f"results/endpoint_evidence_{date}")
    run(args.root, output, include_dec1=args.include_dec1, include_dec2=args.include_dec2)


if __name__ == "__main__":
    main()
