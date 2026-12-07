import itertools
import math

import numpy as np
import pytest

from scripts import expert_weight_change as ewc


def uniform(e):
    return np.full(e, 1 / e)


def test_equal_change_is_not_concentrated():
    m = ewc.layer_measures(np.full(8, .3), uniform(8), uniform(8))
    assert m["mean_change"] == pytest.approx(.3) and m["cv"] == pytest.approx(0)
    assert m["min_over_mean"] == m["max_over_mean"] == pytest.approx(1)
    assert m["unchanged_fraction"] == 0 and m["evenness"] == pytest.approx(1) and m["d0_weighted_ratio"] == pytest.approx(1)


def test_concentrated_change_is_detected():
    """The situation the replay argument assumes: two of eight experts absorb the fine-tuning."""
    rho = np.array([.8, .8, .01, .01, .01, .01, .01, .01])
    d0 = np.array([.02, .02, .16, .16, .16, .16, .16, .16])  # D0 uses the unchanged experts
    share = np.array([.4, .39, .035, .035, .035, .035, .035, .035]) + np.arange(8) * 1e-4
    m = ewc.layer_measures(rho, share / share.sum(), d0)
    assert (m["least_change"], m["most_change"]) == (.01, .8)
    assert m["unchanged_fraction"] == .75 and m["evenness"] == pytest.approx(.25, abs=.01)
    assert m["min_over_mean"] < .1 and m["cv"] > 1 and m["d0_weighted_ratio"] < .25


def test_measures_do_not_depend_on_the_size_of_the_change():
    rho, share = np.array([.1, .2, .3, .4]), np.array([.1, .2, .3, .4])
    a, b = (ewc.layer_measures(k * rho, share, uniform(4)) for k in (1, 5))
    assert b["mean_change"] == pytest.approx(5 * a["mean_change"])
    for name in ("cv", "min_over_mean", "max_over_mean", "unchanged_fraction", "evenness", "usage_spearman"):
        assert a[name] == pytest.approx(b[name])
    assert a["usage_spearman"] == pytest.approx(1)


def test_dense_model_has_no_spread():
    m = ewc.layer_measures(np.array([.25]), np.ones(1), np.ones(1))
    assert m["cv"] == 0 and m["evenness"] == 1 and math.isnan(m["usage_spearman"])


def synthetic_rows(rho):
    """Rows for every selected run; rho(key, layer, expert) gives the change."""
    for key in sorted(ewc.expected_runs()):
        e = key[1]
        for layer, i in itertools.product(range(ewc.N_LAYERS), range(e)):
            yield dict(zip(ewc.RUN, key), layer=layer, expert=i, rho=rho(key, layer, i), ft_share=1 / e, d0_base_load=1 / e)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(ewc, "STEPS", {"starcoderdata": (60,), "wikitext103": (60,)})
    monkeypatch.setattr(ewc, "N_LAYERS", 2)


def test_decision_rule_counts(small):
    # Even change on StarCoderData; on WikiText, experts in the upper half barely change.
    def rho(key, layer, i):
        return .01 if key[0] == "wikitext103" and key[1] > 1 and i >= key[1] / 2 else .4
    runs = ewc.run_arrays(synthetic_rows(rho))
    for r in ewc.concentration(runs):
        supported = r["dataset"] == "wikitext103"
        assert r["n_runs"] == 36
        assert r["runs_supporting_assumption"] == (36 if supported else 0)
        assert r["runs_without_unchanged_experts"] == (0 if supported else 36)


def test_summary_covers_dense_and_sparse_models(small):
    cells = ewc.base_means(ewc.run_arrays(synthetic_rows(lambda k, l, i: .2 + .01 * i)))
    rows = ewc.summary(cells)
    assert len(rows) == 8 and all(r["n_cells"] == 12 for r in rows)
    assert len(ewc.summary(cells, by_pair=True)) == 32
    dense = next(r for r in rows if r["n_experts"] == 1)
    assert dense["mean_change_mean"] == pytest.approx(.2) and math.isnan(dense["usage_spearman_mean"])


def test_mismatch_is_paired_by_base_and_signed(small):
    # Muon fine-tuning doubles the change whatever the pretraining optimizer.
    runs = ewc.run_arrays(synthetic_rows(lambda k, l, i: .2 * (1 + (k[3] == "muon")) * (1 + .1 * (k[4] - 42))))
    for r in ewc.mismatch_tests(ewc.base_means(runs)):
        to_muon = r["switch"] == "adamw to muon"
        assert r["geometric_mean_ratio"] == pytest.approx(2 if to_muon else .5)
        assert r["larger_under_mismatch"] == (r["n"] if to_muon else 0)
        assert r["n"] == (9 if r["scope"] == "sparse" else 3)


def test_replay_association_has_the_right_sign(small):
    def size(d, e, p, q, b):
        return .1 + .01 * e + .05 * (p == "muon") + .02 * (q == "muon") + .001 * (b - 42)
    cells = ewc.base_means(ewc.run_arrays(synthetic_rows(lambda k, l, i: size(*k[:5]))))
    replay = [dict(dataset=d, n_experts=e, pretrain_optimizer=p, ft_optimizer=q, base_seed=b, horizon=60,
                   F_route=-size(d, e, p, q, b), forgetting=1.)
              for d, e, p, q, b in itertools.product(ewc.STEPS, ewc.EXPERTS, ewc.OPTIMIZERS, ewc.OPTIMIZERS, ewc.BASES)]
    for r in ewc.replay_association(cells, replay, draws=200):
        assert r["rho"] == pytest.approx(-1) and r["p_permutation"] < .05


def test_incomplete_or_invalid_tables_are_rejected(small):
    rows = list(synthetic_rows(lambda *_: .1))
    with pytest.raises(ValueError, match="missing experts"):
        ewc.run_arrays(rows[:-1])
    with pytest.raises(ValueError, match="duplicate expert"):
        ewc.run_arrays([*rows, rows[-1]])
    with pytest.raises(ValueError, match="sum to one"):
        ewc.run_arrays([*rows[:-1], dict(rows[-1], ft_share=.9)])


def test_extraction_checks_the_trainer_log(small):
    runs = sorted(ewc.expected_runs())
    states = [dict(zip(ewc.RUN, map(str, k)), state_id=str(n), checkpoint_step=str(k[-1]), d0_expert_update_mean="0.1")
              for n, k in enumerate(runs)]
    experts = [dict(state_id=str(n), eval_set=ev, n_experts=str(k[1]), checkpoint_step=str(k[-1]), layer=l, expert=i,
                    relative_weight_update=.1, cumulative_ft_share=1 / k[1], base_load=1 / k[1])
               for n, k in enumerate(runs) for ev in ("D0", "D1") for l in range(2) for i in range(k[1])]
    assert len(ewc.endpoint_table(states, experts)) == len(experts) // 2  # weights do not depend on the eval set
    states[-1]["d0_expert_update_mean"] = "0.2"
    with pytest.raises(ValueError, match="disagrees with the logged mean"):
        ewc.endpoint_table(states, experts)


def test_committed_table_matches_the_replay_cohort():
    runs = ewc.run_arrays(ewc.read(ewc.OUT / "endpoint_experts.csv.gz"))
    assert len(runs) == 1440 and sum(r["rho"].size for r in runs.values()) == 104400
