from scripts.cross_sparsity_endpoints import equality_minimum, estimator_checks
from scripts.matched_learning import Cohort, Comparison, Curve, Vertex


def point(horizon, learning, forgetting):
    return Vertex(horizon, horizon, horizon, 0.001, learning, forgetting, "source", "pilot")


def test_equality_includes_descending_crossing():
    points = (point(60, 1, 2), point(240, 3, 4), point(960, 1, 0))
    assert equality_minimum(points, 2) == 2


def test_equality_plateau_uses_lowest_vertex():
    points = (point(60, 1, 5), point(240, 1, 3), point(960, 2, 7))
    assert equality_minimum(points, 1) == 3


def test_minimum_learning_can_choose_an_endpoint_above_target():
    horizons = (60, 240, 960)
    cohort = Cohort("starcoderdata", "pilot_seed42", (42,), horizons)
    curve = Curve("adamw", "muon", 42, 1, (point(60, 1, 3), point(240, 2, 5), point(960, 3, 1)))
    comparison = Comparison(cohort, "endpoint", None, (curve,))
    row, = estimator_checks(comparison, 8, 1.5)
    assert row["minimum_forgetting"] == row["measured_only_forgetting"] == 1
    assert row["equality_forgetting"] == 4
    assert row["achieved_learning"] == 3
    assert row["measured_only_horizon"] == 960
