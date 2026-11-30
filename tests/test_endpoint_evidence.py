from pathlib import Path
from collections import Counter
from statistics import mean, stdev

import pytest

from scripts.endpoint_evidence import (
    balanced_values, key, load_csv, merge_endpoints, normalize, run, SOURCE_PATHS,
)


ROOT = Path(__file__).resolve().parent.parent


def test_hierarchical_uncertainty_uses_ft_seeds_or_base_means():
    rows = [dict(base_seed=base, ft_seed=seed, loss=10 * base + seed)
            for base in (42, 43, 44) for seed in (1, 2, 3)]
    assert balanced_values(rows[:3], "loss") == [421, 422, 423]
    values = balanced_values(rows, "loss")
    assert values == [422, 432, 442]
    assert mean(values) == 432 and stdev(values) == 10
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        balanced_values(rows[:-1], "loss")


def test_final_evidence_matches_previous_and_long_does_not_change_fixed_min(tmp_path):
    run(ROOT, tmp_path)
    endpoints = [normalize(r) for r in load_csv(tmp_path / "selected_endpoints.csv")]
    assert len(endpoints) == len({key(r) for r in endpoints}) == 576
    assert Counter(r["base_seed"] for r in endpoints) == {42: 384, 43: 96, 44: 96}
    assert [r for r in endpoints if r["n_experts"] == 16 and r["steps"] > 960] == []
    cells = load_csv(tmp_path / "matched_cells.csv")
    fields = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer")
    common = {tuple(r[k] for k in fields): r for r in cells if r["cohort"] == "common_seed42"}
    available = {tuple(r[k] for k in fields): r for r in cells if r["cohort"] == "all_available_seed42"}
    previous = {tuple(r[k] for k in fields): r for r in load_csv(ROOT / "results/cross_sparsity/matched_cells.csv")}
    assert common.keys() == previous.keys() == available.keys()
    for k, row in common.items():
        for f in ("mean_forgetting", "sd_forgetting", "mean_achieved_learning", "n_above_target"):
            assert float(row[f]) == pytest.approx(float(previous[k][f]), rel=0, abs=1e-12)
            assert float(row[f]) == pytest.approx(float(available[k][f]), rel=0, abs=1e-12)
    old_e8 = {(r["dataset"], r["pretrain_optimizer"]): r
              for r in load_csv(ROOT / "results/e8/matched_learning/summary.csv")
              if r["cohort"] == "main" and r["estimand"] == "endpoint"}
    for row in cells:
        if row["cohort"] == "e8_three_bases":
            previous = old_e8[row["dataset"], row["pretrain_optimizer"]]
            arm = "matched" if row["ft_optimizer"] == row["pretrain_optimizer"] else "mismatched"
            assert float(row["mean_forgetting"]) == pytest.approx(float(previous[arm+"_forgetting_mean"]), rel=0, abs=1e-12)
            assert float(row["sd_forgetting"]) == pytest.approx(float(previous[arm+"_forgetting_sd"]), rel=0, abs=1e-12)


def test_rejects_changed_original_control():
    origin, extension, e8, registry = [load_csv(ROOT / p) for p in SOURCE_PATHS]
    early = next(r for r in extension if r["scope"] == "original")
    early["forgetting"] = str(float(early["forgetting"]) + 0.1)
    with pytest.raises(ValueError, match="duplicate endpoint forgetting differs"):
        merge_endpoints(origin, extension, e8, registry)
