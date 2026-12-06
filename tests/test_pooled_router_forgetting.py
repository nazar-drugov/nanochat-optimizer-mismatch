import csv

import pytest

from scripts import pooled_router_forgetting as prf


def tables(value):
    """Synthetic sources for the full grid; value(key) -> (metric, forgetting)."""
    out = {name: [] for name in prf.SOURCES}
    for d in prf.DATASETS:
        for e in (1, *prf.EXPERTS):
            for p in prf.OPTIMIZERS:
                for q in prf.OPTIMIZERS:
                    for b in prf.BASES:
                        for s in prf.FT_SEEDS:
                            key = (d, e, p, q, b, s)
                            x, f = value(key)
                            for name in out:
                                cols = {c: x for src, c, _ in prf.METRICS.values() if src == name}
                                out[name].append(dict(zip(prf.RUN_KEY, map(str, key)), forgetting=f, **cols))
    return out


def rising(key):
    _, e, p, q, b, s = key
    x = e + 2 * (p != q) * (1 + (p == "muon")) * e / 4 + .1 * (b - 42) + .01 * (p == "muon") + s * 1e-4
    return x, 2 * x


def test_point_counts_ft_averaging_and_perfect_correlation():
    runs = prf.join_runs(tables(rising))
    assert len(runs) == 216  # E = 1 dropped
    points = prf.condition_points(runs)
    assert len(points) == 72
    key = ("starcoderdata", 8, "adamw", "muon", 43)
    assert points[key]["displacement"] == pytest.approx(
        sum(rising((*key, s))[0] for s in prf.FT_SEEDS) / 3)
    for r in prf.correlations(points):
        assert (r["n_pooled"], r["n_per_seed"]) == ((36, 12) if r["comparison"] == "absolute_F" else (18, 6))
        if r["comparison"] == "absolute_F":
            assert r["rho_pooled"] == pytest.approx(1) and r["rho_seed_mean"] == pytest.approx(1)


def test_pooling_can_differ_from_the_per_seed_average():
    # Positive within each seed, but seeds with a larger metric forget less overall.
    def value(key):
        x, _ = rising(key)
        return x + 100 * (key[4] - 42), x - 100 * (key[4] - 42)
    for r in prf.correlations(prf.condition_points(prf.join_runs(tables(value)))):
        if r["comparison"] == "absolute_F":
            assert r["rho_seed_mean"] == pytest.approx(1) and r["rho_pooled"] < 0


def test_switch_is_mismatched_minus_matched_from_the_same_base():
    points = prf.condition_points(prf.join_runs(tables(rising)))
    d = prf.switch_points(points)["wikitext103", 4, "muon", 44]
    a, b = points["wikitext103", 4, "muon", "adamw", 44], points["wikitext103", 4, "muon", "muon", 44]
    assert d["forgetting"] == pytest.approx(a["forgetting"] - b["forgetting"])


def test_incomplete_or_inconsistent_sources_are_rejected():
    t = tables(rising)
    t["expert"].pop()
    with pytest.raises(ValueError, match="cover"):
        prf.join_runs(t)
    t = tables(rising)
    t["router"][-1]["forgetting"] += 1
    with pytest.raises(ValueError, match="forgetting differs"):
        prf.join_runs(t)


def test_reproduces_the_published_per_seed_table():
    """The per-seed columns must equal the saved correlations behind the report's main table."""
    points = prf.condition_points(prf.join_runs(
        {k: prf.read(prf.ROOT / v) for k, v in prf.SOURCES.items()}))
    got = {(r["dataset"], r["comparison"], r["metric"]): r for r in prf.correlations(points)}

    def rows(path):
        with open(prf.ROOT / path, newline="") as f:
            return list(csv.DictReader(f))
    checked = 0
    for r in rows("horizon-diagnostics/matched_forgetting_correlations.csv"):
        g = got[r["dataset"], r["comparison"], r["metric"]]
        assert g["rho_seed_mean"] == pytest.approx(float(r["mean_rho"]))
        assert g["rho_seed_sd"] == pytest.approx(float(r["sd_rho"]), abs=1e-9)
        checked += 1
    for r in rows("matched-router/matched_router_correlations.csv"):
        if r["metric"] == "d0_churn":
            assert got[r["dataset"], r["scope"], "churn"]["rho_seed_mean"] == pytest.approx(float(r["mean"]))
            checked += 1
    names = {col: m for m, (src, col, _) in prf.METRICS.items() if src == "expert"}
    comparison = {"absolute_F": "absolute_F", "switch_delta": "paired_delta_F"}
    for r in rows("token-expert/matched_token_expert_correlations.csv"):
        if r["metric"] in names:
            g = got[r["dataset"], comparison[r["comparison"]], names[r["metric"]]]
            assert g["rho_seed_mean"] == pytest.approx(float(r["mean_rho"]))
            checked += 1
    assert checked == 40  # all ten metrics, two datasets, F and delta F
