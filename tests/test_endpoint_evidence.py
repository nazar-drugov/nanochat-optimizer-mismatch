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


def test_dec1_snapshot_preserves_old_records_and_exact_fixed_minima(tmp_path):
    run(ROOT, tmp_path, include_dec1=True)
    updated = {key(r): r for r in map(normalize, load_csv(tmp_path / "selected_endpoints.csv"))}
    old = {key(r): r for r in map(normalize, load_csv(ROOT / "results/endpoint_evidence_20261130/selected_endpoints.csv"))}
    assert len(updated) == 648
    assert Counter(r["base_seed"] for r in updated.values()) == {42: 456, 43: 96, 44: 96}
    assert all(updated[k] == old[k] for k in old)
    new = [r for k, r in updated.items() if k not in old]
    assert len(new) == 72 and all(r["steps"] in (1920, 3200) and r["base_seed"] == 42 for r in new)
    assert Counter((r["dataset"], r["n_experts"]) for r in new) == {
        ("wikitext103", 1): 24, ("wikitext103", 4): 24, ("starcoderdata", 16): 24,
    }
    for name in ("matched_selections.csv", "matched_per_seed.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / "results/endpoint_evidence_20261130" / name).read_bytes()
    support = load_csv(tmp_path / "matched_support.csv")
    for dataset, expected in (("starcoderdata", (1.3233666412215115, 1.7325073182676596)),
                              ("wikitext103", (0.16986332414588556, 0.3385945882288013))):
        groups = [r for r in support if r["cohort"] == "all_available_seed42" and r["dataset"] == dataset]
        interval = max(float(r["support_min"]) for r in groups), min(float(r["support_max"]) for r in groups)
        assert interval == pytest.approx(expected, abs=1e-12, rel=0)


def test_rejects_dec1_duplicate_control_and_missing_long_seed():
    from scripts.endpoint_evidence import DEC1_EXTENSION_SPECS

    origin, extension, e8, registry = [load_csv(ROOT / p) for p in SOURCE_PATHS]
    name, dataset, experts = DEC1_EXTENSION_SPECS[0]
    new = load_csv(ROOT / name)
    duplicate = next(r for r in new if r["scope"] == "original")
    duplicate["learning"] = str(float(duplicate["learning"]) - 0.1)
    with pytest.raises(ValueError, match="duplicate endpoint learning differs"):
        merge_endpoints(origin, extension, e8, registry, additional_extensions=[(dataset, experts, new)])
    new = [r for r in load_csv(ROOT / name) if not (r["scope"] == "extension" and r["ft_seed"] == "3")]
    with pytest.raises(ValueError, match="incomplete original and extended endpoint coverage"):
        merge_endpoints(origin, extension, e8, registry, additional_extensions=[(dataset, experts, new)])


def test_dec2_completes_five_horizon_seed42_cohorts(tmp_path):
    run(ROOT, tmp_path, include_dec2=True)
    updated = {key(r): r for r in map(normalize, load_csv(tmp_path / "selected_endpoints.csv"))}
    old = {key(r): r for r in map(normalize, load_csv(ROOT / "results/endpoint_evidence_20261201/selected_endpoints.csv"))}
    assert len(updated) == 672
    assert Counter(r["base_seed"] for r in updated.values()) == {42: 480, 43: 96, 44: 96}
    assert all(updated[k] == old[k] for k in old)
    new = [r for k, r in updated.items() if k not in old]
    assert len(new) == 24 and all(
        r["steps"] in (1920, 3200) and r["base_seed"] == 42
        and r["dataset"] == "wikitext103" and r["n_experts"] == 16 for r in new
    )
    for name in ("matched_selections.csv", "matched_per_seed.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / "results/endpoint_evidence_20261201" / name).read_bytes()
    support = load_csv(tmp_path / "matched_support.csv")
    for dataset, expected in (("starcoderdata", (1.3233666412215115, 1.7325073182676596)),
                              ("wikitext103", (0.16986332414588556, 0.3686292374271627))):
        groups = [r for r in support if r["cohort"] == "all_available_seed42" and r["dataset"] == dataset]
        assert len(groups) == 4 and len({r["horizons"] for r in groups}) == 1
        assert len(groups[0]["horizons"].split(",")) == 5
        interval = max(float(r["support_min"]) for r in groups), min(float(r["support_max"]) for r in groups)
        assert interval == pytest.approx(expected, abs=1e-12, rel=0)
