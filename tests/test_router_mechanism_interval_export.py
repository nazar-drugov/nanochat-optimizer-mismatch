import csv
import gzip

import pytest

from scripts.router_mechanism_interval_export import EVENT_FIELDS, export_rows, write_measurements
from scripts.router_mechanism_route_shards import INTERVAL_KINDS


def fixture_rows():
    setup = {"dataset": "starcoderdata", "base_checkpoint_run": "checkpoint", "base_checkpoint_step": "11445",
             "base_seed": "42", "pretrain_optimizer": "adamw", "ft_optimizer": "muon", "ft_seed": "1",
             "lr": "0.001", "cohort": "common_seed42", "base_dir": "/eval/base", "interval_phase": "constant"}
    sparse = {**setup, "n_experts": "8", "base_model_sha256": "sparse"}
    refs = [{**sparse, "run_id": f"run-{h}", "steps": str(h), "state_id": ident, "prev_state_id": prev,
             "checkpoint_step": str(step), "prev_step": str(step-2), "interval_steps": "2"}
            for h in (4, 8) for ident, prev, step in (("first", "", 2), ("second", "first", 4))]
    refs.append({**setup, "n_experts": "1", "base_model_sha256": "dense", "run_id": "dense-4", "steps": "4",
                 "state_id": "dense", "prev_state_id": "", "checkpoint_step": "4", "prev_step": "0", "interval_steps": "4"})
    geometry = {"adjacent_flip": [2, 2, 1], "persistent_nonbase": [4, 0, 1], "return_to_base": [4, 1, 0],
                "new_displacement": [3, 2, 0], "lateral_flip": [4, 1, 0]}
    coverage, intervals, hist = [], [], []
    for row in (refs[0], refs[1], refs[-1]):
        dense = row["n_experts"] == "1"
        for split in ("D0", "D1"):
            observed = split == "D0" or dense
            common = {**{name: row[name] for name in ("state_id", "checkpoint_step", "n_experts")},
                      "eval_set": split, "n_layers": "2", "n_tokens": "5"}
            coverage.append({**common, "hard_routes": str(int(observed))})
            if not observed:
                continue
            interval = {**common, "prev_state_id": row["prev_state_id"], "prev_step": row["prev_step"]}
            intervals.append(interval)
            for kind in INTERVAL_KINDS:
                if dense:
                    counts = [5, 0, 0]
                elif row["prev_state_id"]:
                    counts = geometry[kind]
                else:
                    counts = geometry["adjacent_flip"] if kind in ("adjacent_flip", "new_displacement") else [5, 0, 0]
                interval[f"{kind}_fraction"] = str(sum(k*n for k, n in enumerate(counts))/10)
                hist.extend({**common, "prev_state_id": row["prev_state_id"], "kind": kind,
                             "changed_layers": str(k), "token_count": str(n)} for k, n in enumerate(counts))
    return refs, intervals, coverage, hist


def test_export_retains_branch_refs_and_distinguishes_unavailable_from_structural_zero(tmp_path):
    rows = export_rows(*fixture_rows())
    assert len(rows) == 10
    shared = [r for r in rows if r["state_id"] == "second" and r["eval_set"] == "D0"]
    assert len(shared) == 2
    assert {r["horizon_steps"] for r in shared} == {"4", "8"}
    for row in shared:
        assert row["physical_interval_id"] == "first/second"
        assert row["n_branch_refs"] == 2
        assert float(row["adjacent_flip_fraction"]) == .4
        assert row["adjacent_flip_any_layer_fraction"] == .6
        assert float(row["return_to_base_fraction"]) == .1
        assert row["return_to_base_any_layer_fraction"] == .2
    path = tmp_path / "intervals.csv.gz"
    write_measurements(path, rows)
    original = path.read_bytes()
    write_measurements(path, rows)
    assert path.read_bytes() == original
    with gzip.open(path, "rt") as handle:
        exported = list(csv.DictReader(handle))
    for row in exported:
        if row["eval_set"] != "D1":
            continue
        if row["n_experts"] == "1":
            assert row["status"] == "structural_zero"
            assert all(float(row[key]) == 0 for key in EVENT_FIELDS)
        else:
            assert row["status"] == "unavailable"
            assert all(row[key] == "" for key in EVENT_FIELDS)


def test_export_rejects_a_histogram_that_disagrees_with_saved_layer_fraction():
    refs, intervals, coverage, hist = fixture_rows()
    intervals[1]["adjacent_flip_fraction"] = ".41"
    with pytest.raises(ValueError, match="histogram and saved layer-average fraction disagree"):
        export_rows(refs, intervals, coverage, hist)


def test_export_rejects_predecessor_from_a_different_branch():
    refs, intervals, coverage, hist = fixture_rows()
    with pytest.raises(ValueError, match="not the immediately preceding branch measurement"):
        export_rows([*refs[:2], *refs[3:]], intervals, coverage, hist)


def test_export_rejects_skipped_measured_checkpoint():
    refs, intervals, coverage, hist = fixture_rows()
    refs[1] = dict(refs[1], prev_state_id="", prev_step="0", interval_steps="4")
    with pytest.raises(ValueError, match="not the immediately preceding branch measurement"):
        export_rows(refs, intervals, coverage, hist)


def test_export_checks_that_adjacent_event_partition_conserves_layer_events():
    refs, intervals, coverage, hist = fixture_rows()
    intervals[1]["lateral_flip_fraction"] = ".2"
    for row in hist:
        if row["state_id"] == "second" and row["kind"] == "lateral_flip":
            row["token_count"] = ["3", "2", "0"][int(row["changed_layers"])]
    with pytest.raises(ValueError, match="adjacent event fractions do not conserve"):
        export_rows(refs, intervals, coverage, hist)
