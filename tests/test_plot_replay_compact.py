import csv

import pytest

from scripts import plot_replay_compact as prc
from scripts.plot_replay_by_steps import ROOT, load
from tests.test_plot_replay_by_steps import grid


def test_shares_are_medians_over_nine_cells():
    # One of nine Muon -> AdamW cells is strongly harmed; the median must not move.
    def route(key):
        _, e, pre, ft, b, _ = key
        return -5. if (e, pre, ft, b) == (8, "muon", "adamw", 43) else .1
    shares = prc.pair_shares(load(grid(route)))
    assert len(shares) == 2 * 4 * 5
    for q in shares.values():
        assert q == pytest.approx((10, 10, 10))


def test_outcomes_use_the_interval_and_require_complete_cells():
    def rows(drop=0):
        out = []
        for r in grid():
            lo, hi = {42: (.1, .2), 43: (-.1, .1), 44: (-.2, -.1)}[r["base_seed"]]
            out.append(dict(r, steps=str(r["horizon"]), checkpoint_step=str(r["horizon"]), comparison="cell",
                            R_lo=lo, R_hi=hi))
        return out[:len(out) - drop]
    for c in prc.outcome_counts(rows()).values():
        assert c == {"helps": 12, "insignificant": 12, "harms": 12}
    with pytest.raises(ValueError, match="36"):
        prc.outcome_counts(rows(drop=1))


def test_published_counts_and_figure(tmp_path):
    with open(ROOT / "documents-model/document_replay_trajectory.csv", newline="") as f:
        counts = prc.outcome_counts(csv.DictReader(f))
    assert [counts["starcoderdata", t]["harms"] for t in (60, 240, 960, 1920, 3200)] == [0, 1, 4, 8, 23]
    assert [counts["wikitext103", t]["harms"] for t in (60, 240, 720, 1920, 3200)] == [1, 2, 2, 2, 2]
    with open(ROOT / "horizon-diagnostics/horizon_base_means.csv", newline="") as f:
        prc.plot(prc.pair_shares(load(csv.DictReader(f))), counts, tmp_path)
    assert (tmp_path / "replay_compact.pdf").exists()
