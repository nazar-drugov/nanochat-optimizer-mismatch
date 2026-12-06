import numpy as np
import pytest

from scripts import claim_statistics as cs


@pytest.fixture(scope="module")
def values():
    return cs.matched_values(cs.read(cs.HORIZONS / "matched_learning_base_means.csv"))


def test_sign_tests_count_each_base_once(values):
    rows = {(r["claim"], r["dataset"], r["scope"]): r for r in cs.sign_tests(values)}
    sc, wt = (rows["forgetting", d, "all bases"] for d in cs.DATASETS)
    assert (sc["positive"], sc["n"]) == (24, 24) and sc["p_two_sided"] == pytest.approx(2 / 2 ** 24)
    assert (wt["positive"], wt["n"]) == (21, 24)
    assert rows["forgetting", "wikitext103", "without seed 42"]["n"] == 16
    up = rows["displacement", "starcoderdata", "muon to adamw"]
    assert (up["positive"], up["n"]) == (8, 9) and up["p_two_sided"] == pytest.approx(20 / 2 ** 9)


def test_percentage_gap_is_relative_to_matched_forgetting(values):
    rows = {(r["dataset"], r["pretrain_optimizer"], r["n_experts"]): r for r in cs.percentage_gaps(values)}
    assert len(rows) == 16
    r = rows["starcoderdata", "adamw", 8]
    assert r["percent"] == pytest.approx(100 * r["gap"] / r["matched"]) and r["min_base"] < r["percent"] < r["max_base"]


def test_permutation_p_extremes_and_exact_count():
    x = np.tile(np.arange(6.), (3, 1))
    rho, p = cs.permutation_p(x, x)
    assert rho == pytest.approx(1) and p == pytest.approx(2 / 720)  # identity and reversal
    noise = np.random.default_rng(1).normal(size=(3, 12))
    assert cs.permutation_p(noise, np.random.default_rng(2).normal(size=(3, 12)), draws=500)[1] > .05
    # Monte Carlo p can never be zero.
    y = np.tile(np.arange(12.), (3, 1))
    assert cs.permutation_p(y, y, draws=200)[1] == pytest.approx(1 / 201)


def test_correlations_match_the_published_table(values):
    published = {(r["dataset"], r["metric"], r["comparison"]): float(r["mean_rho"])
                 for r in cs.read(cs.HORIZONS / "matched_forgetting_correlations.csv")}
    name = {"rho(m, F)": "absolute_F", "rho(dm, dF)": "paired_delta_F"}
    rows = cs.correlation_tests(values, draws=50)
    assert len(rows) == 12
    for r in rows:
        assert r["rho"] == pytest.approx(published[r["dataset"], r["metric"], name[r["comparison"]]])


def test_lowest_d0_interpolates_and_takes_the_minimum():
    curve = [(60, 3., 1.), (240, 2., 2.), (960, 1., 1.5)]
    assert cs.lowest_d0(curve, 2.5) == pytest.approx(1.5)  # crossing (1.5) ties with the last endpoint
    assert cs.lowest_d0(curve, 3.) == 1.
    assert cs.lowest_d0(curve, 1.5) == pytest.approx(1.5)


def test_absolute_frontier_respects_the_epoch_limit():
    rows = cs.read(cs.ENDPOINTS)
    full, short = cs.absolute_frontier(rows, False), cs.absolute_frontier(rows, True)
    assert len(full) == len(short) == 40
    # StarCoderData never exceeds one epoch, so only WikiText may change.
    key = "d1_loss_target"
    assert [r[key] for r in full if r["dataset"] == "starcoderdata"] == [r[key] for r in short if r["dataset"] == "starcoderdata"]
    assert [r[key] for r in full if r["dataset"] == "wikitext103"] != [r[key] for r in short if r["dataset"] == "wikitext103"]


def test_target_sensitivity_reproduces_the_published_gaps(values):
    pooled, settings = cs.target_sensitivity(cs.read(cs.ENDPOINTS), grid=3)
    at_target = {(r["dataset"], r["pretrain_optimizer"], r["n_experts"]): r for r in settings
                 if r["target"] == cs.TARGET[r["dataset"]]}
    assert len(at_target) == 16
    for (d, pre, e), r in at_target.items():  # also shows that WikiText runs beyond one epoch do not matter here
        assert r["gap"] == pytest.approx(np.mean([cs.gap(values, d, e, pre, b) for b in cs.BASES]))
    tests = {(r["dataset"], r["target"]): r for r in pooled if r["in_table"]}
    assert len(tests) == 13 and all(r["n"] == 24 for r in tests.values())
    published = {r["dataset"]: r for r in cs.sign_tests(values) if r["claim"] == "forgetting" and r["scope"] == "all bases"}
    for d in cs.DATASETS:
        r = tests[d, cs.TARGET[d]]
        assert (r["positive"], r["p_two_sided"]) == (published[d]["positive"], pytest.approx(published[d]["p_two_sided"]))
