"""Adapt the audited cross-sparsity JSONL cache for provisional model analysis."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from scripts.cross_sparsity_router import layer_mean, read_csv, reduce_saved
from scripts.router_mechanism_extract import schedule
from scripts.router_mechanism_model import write_csv


ORIGINAL = {"starcoderdata": 960, "wikitext103": 720}


def fallback_states(raw_runs, selected_endpoints):
    _, trajectory, endpoints, _ = reduce_saved(raw_runs, selected_endpoints)
    expected = {row["source_run"]: row for row in selected_endpoints}
    saved = defaultdict(dict)
    for row in trajectory:
        saved[row["source_run"], row["checkpoint_step"]][row["eval_set"]] = row
    for raw in raw_runs:
        path = raw["path"]
        src = expected[path]
        horizon = int(src["steps"])
        complete = horizon == ORIGINAL[src["dataset"]]
        if len(raw["measurements"]) != (12 if complete else 1):
            raise ValueError(f"Unexpected measurement coverage in {path}")
        # For 60/240 only the endpoint is available in this export. No
        # baseline-to-endpoint pseudo-interval is included in temporal fits.
        previous, prev_id = (0, "") if complete else ("", "")
        run_id = hashlib.sha256(path.encode()).hexdigest()[:24]
        for measurement in raw["measurements"]:
            point = measurement["point"]
            step = point["step"]
            state_id = hashlib.sha256(f"{path}:{step}".encode()).hexdigest()[:24]
            state = dict(**src, state_id=state_id, run_id=run_id, checkpoint_step=step,
                         prev_step=previous, prev_state_id=prev_id)
            fields = ("learning", "forgetting", "F_route", "F_fixed", "reverse_order", "tokens")
            state.update({key: point[key] for key in fields})
            if complete:
                # Protocol-pinned schedule for the original cross-sparsity pilot.
                timing = schedule(step, previous, horizon, 8, round(.2*horizon))
                means = saved[path, step]
                state.update(warmup_steps=8, **timing,
                             applied_lr=timing["lr_multiplier"] * float(src["lr"]))
            else:
                means = {split: layer_mean(values) for split, values in endpoints[path]["layers"].items()}
                state.update(phase="decay", applied_lr=float(src["lr"])/round(.2*horizon))
            for split, values in means.items():
                prefix = split.lower()
                state.update({f"{prefix}_{key}": value for key, value in values.items()
                              if isinstance(value, (int, float))})
                for key in ("soft_entropy_nats", "soft_tv_base_current"):
                    if key in values:
                        state[f"{prefix}_{key}_mean"] = values[key]
            yield state
            previous, prev_id = step, state_id


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-file", type=Path, required=True)
    parser.add_argument("--endpoints", type=Path, default=Path("results/cross_sparsity/selected_endpoints.csv"))
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    args = parser.parse_args()
    with args.raw_file.open() as stream:
        raw = [json.loads(line) for line in stream]
    rows = list(fallback_states(raw, read_csv(args.endpoints)))
    write_csv(args.states, rows)
    metadata = {
        "raw_file": str(args.raw_file),
        "raw_file_sha256": digest(args.raw_file),
        "endpoint_manifest": str(args.endpoints),
        "endpoint_manifest_sha256": digest(args.endpoints),
        "states_csv_sha256": digest(args.states),
        "paired_base_seed": 42,
        "state_rows": len(rows),
        "run_rows": len(raw),
        "complete_trajectories": sum(len(row["measurements"]) > 1 for row in raw),
        "limitation": ("Original-horizon measurements and short endpoints only. Logical state IDs; "
                       "physical hard-link identities, adjacent hard routes, final training fingerprints "
                       "and the full LR grid are unavailable in this cache."),
    }
    args.provenance.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
